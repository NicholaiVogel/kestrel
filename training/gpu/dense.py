"""Fixed rollout size, sample reuse and LR schedule. Split existing permutations more finely."""

from post import *

NAME = "dense25"
LANES = 64
MINIBATCH = LANES * 32
ACTOR = 5 * (WORLDS // LANES)
CRITIC = 2 * (BATCH // MINIBATCH)


class Dense(Loop):
    def _epoch_steps(self, key, indices):
        # Actor indices select entire 32-step sequences, critic indices individual samples.
        n = LANES if key == "actor" else MINIBATCH
        dense = indices.reshape(-1, n)
        assert len(dense) == (ACTOR if key == "actor" else CRITIC)
        if self.audit:
            size = WORLDS if key == "actor" else BATCH
            assert torch.equal(
                dense.view(-1, size).sort(1).values,
                torch.arange(size, device="cuda")[None].expand(
                    dense.numel() // size, -1
                ),
            )
        return super()._epoch_steps(key, dense)

    @torch.no_grad()
    def probe_mean(self):
        b = self._exp_buffer
        obs = self._obs_norm.normalize(b.get_data("obs")[:, :128])
        h = b.get_data("hidden")[0, :128]
        feats = self._model.unroll(obs, h, b.get_data("done")[:, :128], self.carry)
        return self._model._action_dist(feats).mode

    def optimize(self, verify=False):
        self.audit = verify
        old = self.probe_mean()
        info = super().optimize(verify)
        new = self.probe_mean()
        sd = self._model._action_dist._logstd_net.detach().exp()
        kl = 0.5 * (((new - old) / sd) ** 2).sum(-1).mean()
        assert torch.isfinite(kl)
        info.update(
            sampled_kl=float(kl),
            actor_updates=self._iter * ACTOR,
            critic_updates=self._iter * CRITIC,
        )
        return info
