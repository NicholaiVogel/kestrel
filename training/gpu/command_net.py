"""Command policy: SI-unit forward/left/yaw requests, onboard feedback and memory."""

import torch
from torch import nn


def up_vector(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1
    )


def heading(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def local_xy(q, xy):
    a = heading(q)
    c, s = a.cos(), a.sin()
    x, y = xy.unbind(-1)
    return torch.stack((c * x + s * y, c * y - s * x), -1)


def waypoint(delta_xy, q):
    """A waypoint source of the same 3 commands as a joystick. Never emits joint targets."""
    local = local_xy(q, delta_xy)
    dist = local.norm(dim=-1)
    angle = torch.atan2(local[:, 1], local[:, 0])
    speed = (dist * 0.8).clamp_max(0.12) * angle.cos().clamp_min(0.0)
    cmd = torch.stack(
        (speed, torch.zeros_like(speed), (angle * 1.5).clamp(-0.8, 0.8)), 1
    )
    return torch.where((dist < 0.025)[:, None], 0.0, cmd)


def local_motion(q, vel):
    # Privileged: scoring and value network only. Project angular rate onto world up.
    yaw = (up_vector(q) * vel[:, 3:6]).sum(-1, keepdim=True)
    return torch.cat((local_xy(q, vel[:, :2]), yaw), 1)


def observe(joints, imu_q, imu, pressure, command):
    return torch.cat(
        (
            joints,
            up_vector(imu_q) * 2,
            imu[:, :3] * 0.35,
            imu[:, 3:] * 0.07,
            pressure * 0.45,
            command[:, :2] * 10,
            command[:, 2:],
        ),
        1,
    ).clamp(-5, 5)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(100, 128), nn.ELU(), nn.Linear(128, 96), nn.ELU()
        )
        self.cell = nn.GRU(96, 96)
        self.out = nn.Linear(96, 20)
        nn.init.orthogonal_(self.out.weight, gain=0.04)
        nn.init.zeros_(self.out.bias)

    def forward(self, feedback, h):
        z, state = self.cell(self.encoder(feedback), h)
        return self.out(z), state


def score(motion, cmd, z, up, flags, change, jerk):
    # Smooth recovery signal even without sole contact. No specified stepping rhythm.
    height = ((z - 0.035) / 0.145).clamp(0, 1)
    vertical = ((up + 1) * 0.5).clamp(0, 1)
    stand = height.square() * vertical.pow(4)
    dv = motion - cmd
    track = (-dv[:, :2].square().sum(1) / 0.011).exp()
    turn = (-dv[:, 2].square() / 0.36).exp()
    contact = (flags[:, 0] > 0).float()
    impact = (flags[:, 2:].sum(1) - 12).clamp(0, 30)
    smooth = change.square().mean(1) + 0.35 * jerk.square().mean(1)
    return 0.15 * (
        0.4 * height
        + 0.3 * vertical
        + stand * (0.5 + 1.8 * track + 0.7 * turn)
        - 0.25 * contact
        - 0.006 * impact
        - 5 * smooth
    )
