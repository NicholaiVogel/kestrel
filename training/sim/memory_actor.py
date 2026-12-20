"""Tied-depth transformer. Each completed tick updates exactly one temporal state."""

from agent_env import *
import learning.ppo_model as ppo_model
from torch.nn.functional import scaled_dot_product_attention

HIDDEN = 64


class Block(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.pre = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.mix = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x)).view(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        )
        mix = scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.mix(mix)
        return x + self.ff(x)


class HistoryModel(ppo_model.PPOModel):
    def _build_actor(self, config, env):
        assert env.get_obs_space().shape == (295,)
        self.depth = config["depth"]
        self.pose = nn.Linear(38, 32)
        self.intent = nn.Linear(45, 32)
        self.joints = nn.Linear(80, 32)
        self.body = nn.Linear(18, 32)
        self.tags = nn.Parameter(torch.randn(1, 7, 32) * 0.08)
        self.block = Block()
        self.norm = nn.LayerNorm(32)
        self.gru = nn.GRUCell(7 * 32, HIDDEN)
        self.readout = nn.Sequential(nn.Linear(HIDDEN, 128), nn.SiLU())
        self._action_dist = self._build_action_distribution(config, env, self.readout)

    def get_actor_params(self):
        critic = set(self.get_critic_params())
        return [v for v in self.parameters() if v not in critic]

    def eval_actor(self, obs):
        raise RuntimeError("Use features with explicit temporal state")

    def encode(self, x):
        motion = self.pose(x[:, :152].reshape(-1, 4, 38))
        extra = torch.stack(
            [
                self.intent(torch.cat([x[:, 152:184], x[:, 282:]], 1)),
                self.joints(x[:, 184:264]),
                self.body(x[:, 264:282]),
            ],
            1,
        )
        tokens = torch.cat([motion, extra], 1) + self.tags
        for _ in range(self.depth):
            tokens = self.block(tokens)
        return self.norm(tokens).flatten(1)

    def features(self, x, h, carry):
        h = self.gru(self.encode(x), h * carry)
        return self.readout(h), h

    def unroll(self, x, h, done, carry):
        # Attention never crosses ticks. Only the GRU sees previous ticks.
        toks = self.encode(x.flatten(0, 1)).reshape(len(x), x.size(1), -1)
        hist = []
        for i in range(len(x)):
            if i:
                h = h * (done[i - 1] == 0).unsqueeze(1)
            h = self.gru(toks[i], h * carry)
            hist.append(h)
        return self.readout(torch.cat(hist, 0))


class RecurrentAgent(ppo_agent.PPOAgent):
    def _build_model(self, cfg):
        self._model = HistoryModel(cfg["model"], self._env)

    def __init__(self, cfg, env, carry):
        super().__init__(cfg, env, "cpu")
        self.carry = float(carry)
        self.h = torch.zeros(self.get_num_envs(), HIDDEN)

    def reset_state(self, lanes=None):
        if lanes is None:
            self.h.zero_()
        else:
            self.h[lanes] = 0

    def _reset_envs(self, env_ids=None):
        self.reset_state(env_ids)
        return super()._reset_envs(env_ids)

    def _decide_action(self, obs, info):
        old = self.h
        x = self._obs_norm.normalize(obs)
        features, self.h = self._model.features(x, old, self.carry)
        d = self._model._action_dist(features)
        assert self._get_exp_prob() == 1.0
        act = d.sample() if self._mode == base_agent.AgentMode.TRAIN else d.mode
        return self._a_norm.unnormalize(act.detach()), dict(
            a_logp=d.log_prob(act).detach(),
            rand_action_mask=torch.ones(len(x)),
            hidden=old,
        )

    def _record_data_pre_step(self, obs, info, action, action_info):
        super()._record_data_pre_step(obs, info, action, action_info)
        self._exp_buffer.record("hidden", action_info["hidden"])

    def sequence_loss(self, lanes):
        buf = self._exp_buffer
        grab = lambda k: buf.get_data(k)[:, lanes]
        x = self._obs_norm.normalize(grab("obs"))
        done = grab("done")
        h = buf.get_data("hidden")[0, lanes]
        feat = self._model.unroll(x, h, done, self.carry)
        dist = self._model._action_dist(feat)
        lp = dist.log_prob(self._a_norm.normalize(grab("action").flatten(0, 1)))
        ratio = (lp - grab("a_logp").flatten()).exp()
        adv = grab("adv").flatten()
        lo = 1 - self._ppo_clip_ratio
        hi = 1 + self._ppo_clip_ratio
        cost = (
            -torch.minimum(ratio * adv, ratio.clamp(lo, hi) * adv).mean()
            + self._action_bound_weight * self._compute_action_bound_loss(dist).mean()
        )
        return cost, ratio.detach()

    def _update_actor(self, batch_size, num_steps):
        n = self.get_num_envs()
        per = batch_size // self._steps_per_iter
        assert per > 0 and n % per == 0 and self._actor_epochs * (n // per) == num_steps
        values = []
        for _ in range(self._actor_epochs):
            for lanes in torch.randperm(n).split(per):
                loss, ratio = self.sequence_loss(lanes)
                self._actor_optimizer.step(loss)
                values.append(
                    torch.stack(
                        [
                            loss.detach(),
                            ratio.mean(),
                            ((ratio - 1).abs() > self._ppo_clip_ratio).float().mean(),
                        ]
                    )
                )
        v = torch.stack(values).mean(0)
        return dict(actor_loss=v[0], imp_ratio=v[1], clip_frac=v[2])


def make(n=96, threads=9, seed=91243, carry=True, depth=3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = Solo(n, threads, seed)
    cfg = yaml.safe_load((P / "agent.yaml").read_text())
    cfg["normalizer_samples"] = 0
    cfg["model"]["depth"] = depth
    agent = RecurrentAgent(cfg, env, carry)
    agent._init_train()
    agent._curr_obs, agent._curr_info = agent._reset_envs()
    return env, agent
