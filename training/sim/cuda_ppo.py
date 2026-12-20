from extend import *
import copy


def optimizer(g, key):
    return getattr(g, "_" + key + "_optimizer")._optimizer


class DeviceLearner(RecurrentAgent):
    def __init__(self, host, ck):
        assert torch.cuda.is_available() and not mp_util.enable_mp()
        torch.set_float32_matmul_precision("highest")
        # Preserve the host sampler's RNG despite constructing a second module.
        rng = torch.get_rng_state()
        ppo_agent.PPOAgent.__init__(self, host._config, host._env, "cuda")
        self.carry = host.carry
        self.load_state_dict(ck["agent"])
        self._init_train()
        for key in ("actor", "critic"):
            opt = optimizer(self, key)
            state = copy.deepcopy(ck[key])
            for group in state["param_groups"]:
                group.update(fused=True, capturable=True, foreach=False)
            opt.load_state_dict(state)
            assert (opt.state or ck["steps"] == 0) and all(
                s["step"].is_cuda and s["exp_avg"].is_cuda for s in opt.state.values()
            )
        torch.set_rng_state(rng)
        self.graphs = {}
        self._pinned = {}
        self.cpu_out = {
            k: torch.empty_like(t, device="cpu", pin_memory=True)
            for k, t in self.state_dict().items()
        }

    def _one(self, key, index):
        if key == "actor":
            loss, ratio = self.sequence_loss(index)
            self._actor_optimizer.step(loss)
            return torch.stack(
                (
                    loss.detach(),
                    ratio.mean(),
                    ((ratio - 1).abs() > self._ppo_clip_ratio).float().mean(),
                )
            )
        batch = {
            k: self._exp_buffer.get_data_flat(k)[index] for k in ("obs", "tar_val")
        }
        loss = self._compute_critic_loss(batch)["critic_loss"]
        self._critic_optimizer.step(loss)
        return loss.detach()

    def _capture(self, key, index):
        # Warmup uses real data but must not advance parameters, moments or Adam counters.
        opt = optimizer(self, key)
        live = [p for group in opt.param_groups for p in group["params"]]
        live.extend(
            t
            for state in opt.state.values()
            for t in state.values()
            if torch.is_tensor(t)
        )
        snapshot = [p.detach().clone() for p in live]
        held = index.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._one(key, held)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = self._one(key, held)
        torch.cuda.synchronize()
        with torch.no_grad():
            for param, old in zip(live, snapshot):
                param.copy_(old)
        self.graphs[key] = (graph, held, out)

    def _epoch_steps(self, key, indices):
        stats = []
        # Initialize Adam moments on a real minibatch, not a fake optimization step.
        if not optimizer(self, key).state:
            stats.append(self._one(key, indices[0]).clone())
            indices = indices[1:]
        if key not in self.graphs:
            self._capture(key, indices[0])
        graph, held, out = self.graphs[key]
        for batch in indices:
            held.copy_(batch)
            graph.replay()
            stats.append(out.clone())
        return torch.stack(stats).mean(0)
