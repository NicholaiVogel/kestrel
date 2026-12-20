"""Recurrent PPO on 32 motions with supervised rehearsal."""

from dense import *
from sense_aux import Corrected, predict
from cuda_ppo import DeviceLearner
from plant import ft, it, base_env

PRACTICE = 16
WEIGHT = 4.0
ORDER_SEED = 48919


def seed_path(name):
    assert name == "sense"
    return S / "supervised/ready.pt"


def settings(name):
    manifest = json.loads((Q / "walk32.json").read_text())
    assert fingerprint(D / "walk32.npz") == manifest["bank"]
    files = [
        "sim/agent_env.py",
        "sim/memory_actor.py",
        "sim/cuda_ppo.py",
        "sim/sense_aux.py",
        "sim/varied.py",
        "agent.yaml",
        "gpu/paired.py",
        "gpu/kernels.py",
        "gpu/plant.py",
        "gpu/dense.py",
        "gpu/learn.py",
        "../simulation/Inertial.xml",
        "data/labels.npz",
        "data/bank.npz",
        "data/walk32.npz",
        "qa/manifest.json",
    ]
    return dict(
        arm=name,
        source=fingerprint(seed_path(name)),
        goal=GOAL,
        batch=BATCH,
        settings=dict(seed=145913, depth=3),
        inputs={f: fingerprint(P / f) for f in files},
        replay=dict(frames=PRACTICE * 32, weight=WEIGHT, order_seed=ORDER_SEED),
        motions=[r["clip"] for r in manifest["clips"]],
    )


def fresh_arm(meta):
    e, g = make(96, 8, 145913)
    seed = load(seed_path(meta["arm"]))
    init = load(S / "supervised/random.pt")
    assert all(torch.equal(init[k], v) for k, v in g.state_dict().items())
    assert all(torch.equal(init[k], v) for k, v in seed.items() if "critic" in k)
    return dict(
        meta=meta,
        agent=seed,
        steps=0,
        i=0,
        torch=torch.get_rng_state(),
        actor=optimizer(g, "actor").state_dict(),
        critic=optimizer(g, "critic").state_dict(),
    )


class Rehearsal(Dense):
    def __init__(self, ck, n):
        super().__init__(ck, n)
        self.practice_bank = Corrected("train")
        assert len(set(self.practice_bank.clips)) == 772 and all(
            self.practice_bank.rows[i]["partition"] == "train"
            for i in set(self.practice_bank.clips)
        )
        # Independent CPU generator keeps rollout and PPO shuffling streams unchanged.
        rng = torch.Generator().manual_seed(ORDER_SEED)
        total = LIMIT * ACTOR * PRACTICE
        perm = torch.cat(
            [
                torch.randperm(self.practice_bank.count, generator=rng)
                for _ in range(math.ceil(total / self.practice_bank.count))
            ]
        )[:total]
        self.order = perm.reshape(LIMIT, ACTOR, PRACTICE).cuda()

    def practice(self, indices):
        # Same prediction task as pretraining. No gradient to value network, no teacher at inference.
        err = predict(self, self.practice_bank, indices)
        return err.square().mean() + 0.08 * (err / self._a_norm._std).square().mean()

    def _one(self, key, index):
        if key != "actor":
            return super()._one(key, index)
        loss, ratio = self.sequence_loss(index[:LANES])
        reg = self.practice(index[LANES:])
        joint = loss + WEIGHT * reg
        self._actor_optimizer.step(joint)
        return torch.stack(
            (
                loss.detach(),
                ratio.mean(),
                ((ratio - 1).abs() > self._ppo_clip_ratio).float().mean(),
                reg.detach(),
                joint.detach(),
            )
        )

    def _epoch_steps(self, key, indices):
        if key != "actor":
            return super()._epoch_steps(key, indices)
        ppo = indices.reshape(-1, LANES)
        replay = self.order[self._iter]
        assert len(ppo) == len(replay) == ACTOR
        if self.audit:
            assert torch.equal(
                ppo.view(-1, WORLDS).sort(1).values,
                torch.arange(WORLDS, device="cuda")[None].expand(
                    self._actor_epochs, -1
                ),
            )
        # Index both batches through the graph's dynamic input. No index frozen at capture.
        stats = DeviceLearner._epoch_steps(self, key, torch.cat((ppo, replay), 1))
        self.practice_stats = stats[3:]
        return stats[:3]

    def optimize(self, verify=False):
        info = super().optimize(verify)
        reg, joint = self.practice_stats.tolist()
        assert (
            math.isfinite(joint)
            and reg > 0
            and math.isclose(joint, info["actor_loss"] + WEIGHT * reg, abs_tol=1e-5)
        )
        info.update(
            replay_loss=reg,
            combined=joint,
            practice_frames=self._iter * ACTOR * PRACTICE * 32,
        )
        return info


class MotionBank:
    def __init__(self, plant):
        self.plant = plant
        with np.load(D / "walk32.npz") as b:
            self.k = len(b["lengths"])
            assert self.k == 32 and plant.n % self.k == 0
            self.lane = torch.arange(plant.n, device="cuda") % self.k
            self.exposure = torch.zeros(self.k, dtype=torch.long, device="cuda")
            self.lookup = it(np.repeat(np.arange(self.k), b["lengths"]))
            self.start = it(b["offsets"])[self.lane]
            self.last = self.start + it(b["lengths"])[self.lane] - 1
            self.count = it(b["counts"])[self.lane]
            self.offset = it(np.cumsum(b["counts"]) - b["counts"])[self.lane]
            self.neutral = torch.full_like(self.start, -1)
            self.errors = torch.zeros_like(self.start, dtype=torch.bool)
            plant.valid = it(b["valid"])
            plant.score = ft(b["features"][:, :184])
            plant.clock = ft(b["features"][:, 184:])
            plant.refs = [ft(b[f"r{i}"]) for i in range(7)]
            plant.bankq = torch.cat((plant.bankq[:1], ft(b["bankq"])), 0)
            plant.bankv = torch.cat((plant.bankv[:1], ft(b["bankv"])), 0)

    def __getattr__(self, name):
        return getattr(self.plant, name)

    def draw(self):
        random_slot = (
            self.offset + (torch.rand(self.n, device="cuda") * self.count).long()
        )
        return torch.where(
            torch.rand(self.n, device="cuda") < 0.85,
            self.valid[random_slot],
            self.neutral,
        )

    def set(self, start, mask=None):
        if mask is None:
            mask = self.all
        self.plant.set(start, mask)
        self.i.copy_(torch.where(mask & (start < 0), self.start, self.i))
        self.errors.logical_or_((self.i < self.start) | (self.i >= self.last))

    def tick(self, act):
        # Count actual command indices, not a theoretical allocation. Frozen offsets exclude padding.
        seen = self.lookup[self.i]
        self.errors.logical_or_(seen != self.lane)
        self.exposure.scatter_add_(0, seen, torch.ones_like(seen))
        self.plant.tick(act)

    def reward(self):
        # Base supplies the unmodified physical failure mask and imitation/contact reward.
        # Its single-clip time limit is replaced, never combined with the per-lane horizon.
        reward, flags = self.plant.reward()
        fail = flags == base_env.DoneFlags.FAIL.value
        self.errors.logical_or_((self.i <= self.start) | (self.i > self.last))
        return reward, torch.where(
            fail,
            flags,
            torch.where(self.i >= self.last, base_env.DoneFlags.TIME.value, 0),
        ).int()

    def check(self):
        self.plant.check()
        assert not self.errors.any(), "clip boundary crossed"


class Many(Rehearsal):
    def __init__(self, ck, n):
        super().__init__(ck, n)
        self.w = MotionBank(self.w)
        self._env.plant = self.w
        self.w.set(self.draw())
        self.initial = self.w.i.clone()
        self.exposure = torch.tensor(
            ck.get("exposure", [0] * self.w.k), device="cuda", dtype=torch.long
        )
        self.w.exposure = self.exposure

    def draw(self):
        if isinstance(self.w, MotionBank):
            return self.w.draw()
        return super().draw()

    def optimize(self, verify=False):
        b = self._exp_buffer
        assert self.w is self._env.plant
        # Tally the per-clip exposure of every populated lane, including partial resets.
        step = b.get_data("obs")
        assert step.size(1) == self.n and step.size(0) == 32
        assert (self.exposure == (self.nstep + step.size(0) * self.n) // self.w.k).all()
        stats = super().optimize(verify)
        assert int(self.exposure.sum()) == self.nstep
        return stats


def run(name, stop_at):
    assert name == "sense" and stop_at <= LIMIT
    out = S / name
    out.mkdir(exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = settings(name)
    path = out / "resume.pt"
    if path.exists():
        ck = load(path)
        assert ck["meta"] == meta
    else:
        ck = fresh_arm(meta)
        original = load(seed_path(name))
        assert all(torch.equal(original[k], v) for k, v in ck["agent"].items())
        save(path, ck)
        save(out / "net-000000000.pt", ck["agent"])
        dump(out / "config.json", meta)
    if ck["i"] >= stop_at:
        return
    block = min(30, stop_at - ck["i"])
    g = Many(ck, WORLDS)
    start = g.nstep
    assert start == ck["i"] * BATCH
    lr = {}
    for k in ("actor", "critic"):
        opt = optimizer(g, k)
        group = opt.param_groups[0]
        lr[k] = torch.tensor(float(group["lr"]), device="cuda")
        group["lr"] = lr[k]

    def checkpoint():
        state = {k: v.cpu() for k, v in g.state_dict().items()}
        assert all(torch.isfinite(v).all() for v in state.values())
        snap = dict(
            meta=meta,
            exposure=g.exposure.tolist(),
            steps=g.nstep,
            i=g._iter,
            actor=cpuopt(g, "actor"),
            critic=cpuopt(g, "critic"),
            agent=state,
            torch=torch.get_rng_state(),
            device_rng=torch.cuda.get_rng_state(),
        )
        for key, num in [("actor", ACTOR), ("critic", CRITIC)]:
            assert snap[key]["state"] and all(
                int(s["step"]) == num * g._iter for s in snap[key]["state"].values()
            )
            snap[key]["param_groups"][0]["lr"] = float(lr[key])
            assert all(
                torch.isfinite(v["exp_avg"]).all() for v in snap[key]["state"].values()
            )
        assert g.nstep == BATCH * g._iter
        save(out / f"net-{g.nstep:09d}.pt", state)
        save(path, snap)

    print("start", start, "from", meta["source"], flush=True)
    t0 = time.monotonic()
    for j in range(block):
        frac = g.nstep / GOAL
        lr["actor"].fill_(0.00010 * (1 - 0.63 * frac))
        lr["critic"].fill_(0.00035 * (1 - 0.65 * frac))
        with torch.no_grad():
            g._model._action_dist._logstd_net.fill_(np.log(0.070 - 0.044 * frac))
        t = time.monotonic()
        g.roll()
        stats = g.optimize(j == 0)
        elapsed = time.monotonic() - t
        stop = g._iter >= LIMIT or j + 1 == block or time.monotonic() - t0 >= 230
        saved = stop or g._iter % 10 == 0 or j == 0
        if saved:
            checkpoint()
        row = dict(
            per_clip=g.nstep // 32,
            steps=g.nstep,
            goal=GOAL,
            iterations=g._iter,
            done=g._iter >= LIMIT,
            committed=saved,
            actor_lr=float(lr["actor"]),
            sps=BATCH / elapsed,
            free_mib=headroom(),
            **stats,
        )
        dump(out / "live.json", row)
        if saved:
            dump(out / "status.json", row)
        print(json.dumps(row), flush=True)
        if stop:
            break
    assert load(path)["steps"] == g.nstep and not g.w.over.any()
    print("commit", g.nstep, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
