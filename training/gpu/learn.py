"""GPU-only Direct training path. Original CPU evaluation is a separate process."""

from plant import *
from run_cuda import cpuopt
from types import SimpleNamespace


def headroom():
    free, total = torch.cuda.mem_get_info()
    assert free > 6 * 1024**3, ("insufficient shared device headroom", free)
    return free / 1024**2


class Spaces(base_env.BaseEnv):
    def __init__(self, plant):
        super().__init__(False)
        self.n = plant.n
        self.plant = plant
        self._action_space = spaces.Box(
            (base - width).astype("f"), (base + width).astype("f")
        )
        self._obs_space = spaces.Box(-np.inf, np.inf, (295,), dtype=np.float32)

    def reset(self, env_ids=None):
        mask = (
            self.plant.all
            if env_ids is None
            else torch.zeros_like(self.plant.all).scatter_(0, env_ids, True)
        )
        self.plant.set(-torch.ones_like(self.plant.i), mask)
        return self.plant.obs(), {}

    def step(self, action):
        self.plant.tick(action)
        r, d = self.plant.reward()
        return self.plant.obs(), r, d, {}

    def get_num_envs(self):
        return self.n

    def get_obs_space(self):
        return self._obs_space


class Loop(DeviceLearner):
    def __init__(self, ck, n):
        torch.manual_seed(ck["meta"]["settings"]["seed"])
        torch.set_rng_state(ck["torch"])
        cfg = yaml.safe_load((P / "agent.yaml").read_text())
        cfg["model"]["depth"] = ck["meta"]["settings"]["depth"]
        plant = Plant(n)
        super().__init__(
            SimpleNamespace(_config=cfg, _env=Spaces(plant), carry=1.0), ck
        )
        self.n = n
        self.nstep = ck["steps"]
        self._iter = ck["i"]
        self.w = plant
        self.h = torch.zeros(n, HIDDEN, device="cuda")
        self.hits = torch.zeros((32, n), device="cuda")
        self.seedbank = self.w.valid
        self.neutral = torch.full((n,), -1, device="cuda", dtype=torch.long)
        self._sample_count = self.nstep
        self._normalizer_samples = 0
        self._exp_buffer.clear()
        self.eval()
        self.set_mode(base_agent.AgentMode.TRAIN)
        if "device_rng" in ck:
            torch.cuda.set_rng_state(ck["device_rng"])
        self.w.set(self.draw())
        self.initial = self.w.i.clone()
        self.vram = headroom()

    def draw(self):
        ids = torch.randint(len(valid), (self.n,), device="cuda")
        return torch.where(
            torch.rand(self.n, device="cuda") < 0.85, self.seedbank[ids], self.neutral
        )

    @torch.no_grad()
    def roll(self):
        self.eval()
        b = self._exp_buffer
        b.reset()
        w = self.w
        for j in range(self._steps_per_iter):
            obs = w.obs()
            old = self.h
            features, h = self._model.features(
                self._obs_norm.normalize(obs), old, self.carry
            )
            dist = self._model._action_dist(features)
            a0 = dist.mode + torch.randn_like(dist.mode) * dist.stddev
            act = self._a_norm.unnormalize(a0)
            b.record("obs", obs)
            b.record("hidden", old)
            b.record("action", act)
            b.record("a_logp", dist.log_prob(a0))
            b.record("rand_action_mask", torch.ones_like(a0[:, 0]))
            next_obs, r, done, _ = self._env.step(act)
            b.record("next_obs", next_obs)
            b.record("reward", r)
            b.record("done", done)
            b.inc()
            mask = done != 0
            self.h = h.masked_fill(mask[:, None], 0.0)
            self.hits[j].copy_(w.flags[:, 0] > 0)
            w.set(self.draw(), mask)
        torch.cuda.synchronize()
        w.check()

    def optimize(self, verify=False):
        self.eval()
        self._build_train_data()
        b = self._exp_buffer
        n = self.n
        t = self._steps_per_iter
        if verify:
            assert all(tensor.is_cuda for tensor in b._buffers.values())
            done = b.get_data("done")
            h = b.get_data("hidden")
            assert not h[1:][done[:-1] != 0].any()
            with torch.no_grad():
                _, ratio = self.sequence_loss(torch.arange(min(96, n), device="cuda"))
                error = float((ratio - 1).abs().max())
                assert error < 0.001, error
                print(
                    "on-policy ratio error",
                    error,
                    "reset count",
                    int((done != 0).sum()),
                )
        self.train()
        bs = self._critic_batch_size * n
        lanes = self._actor_batch_size * n // t
        assert n % lanes == 0 and (n * t) % bs == 0
        crit = torch.stack(
            [
                b._sample_rand_idx(bs).clone()
                for _ in range(self._critic_epochs * (n * t // bs))
            ]
        )
        act = torch.stack(
            [torch.randperm(n, device="cuda") for _ in range(self._actor_epochs)]
        ).reshape(-1, lanes)
        value = self._epoch_steps("critic", crit)
        policy = self._epoch_steps("actor", act)
        torch.cuda.synchronize()
        self._iter += 1
        self.nstep += t * n
        self._sample_count = self.nstep
        stats = (
            torch.stack(
                (
                    value,
                    *policy.unbind(),
                    b.get_data("reward").mean(),
                    self.hits.mean(),
                    (b.get_data("done") != 0).float().mean(),
                )
            )
            .detach()
            .cpu()
            .tolist()
        )
        assert np.isfinite(stats).all()
        return dict(
            zip(
                (
                    "critic_loss",
                    "actor_loss",
                    "ratio",
                    "clip_frac",
                    "mean_reward",
                    "contact_fraction",
                    "end_fraction",
                ),
                stats,
            )
        )
