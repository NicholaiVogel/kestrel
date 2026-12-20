"""Export only the learned actor for the 50 Hz simulation. No inference-time optimizer, contact response, or gait generator."""

from evaluate import *


class Actor(nn.Module):
    def __init__(self, g, e):
        super().__init__()
        model = g._model
        self.out = model._action_dist._mean_net
        for k in (
            "pose",
            "intent",
            "joints",
            "body",
            "tags",
            "block",
            "norm",
            "gru",
            "readout",
            "depth",
        ):
            setattr(self, k, getattr(model, k))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.in_features = int(module.in_features)
                module.out_features = int(module.out_features)
        for k, v in [
            ("mean", g._obs_norm._mean),
            ("std", g._obs_norm._std),
            ("offset", g._a_norm._mean),
            ("scale", g._a_norm._std),
            ("low", torch.Tensor(e._action_space.low)),
            ("high", torch.Tensor(e._action_space.high)),
        ]:
            self.register_buffer(k, v.detach().clone())

    encode = HistoryModel.encode

    def forward(
        self,
        motion: torch.Tensor,
        sensors: torch.Tensor,
        clock: torch.Tensor,
        memory: torch.Tensor,
    ):
        x = torch.cat((motion, sensors, clock), 1)
        h = torch.clamp((x - self.mean) / self.std, -10.0, 10.0)
        m = self.gru(self.encode(h), memory)
        return torch.clamp(
            self.out(self.readout(m)) * self.scale + self.offset,
            min=self.low,
            max=self.high,
        ), m
