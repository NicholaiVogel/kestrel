"""Task rewards used only in the second command experiment."""

import torch


def command_at(group, speed, on, off, t):
    moving = (
        (group == 0)
        | ((group == 1) & (t >= on))
        | ((group == 2) & (t < off))
        | ((group == 4) & (t >= on) & (t < off))
    )
    return moving.float() * speed


def tracking(v, cmd, upright, yaw):
    # Reward forward progress through the whole episode; standing still is not walking.
    speed = cmd[:, 0]
    err = v - cmd
    speed_match = (-err[:, 0].square() / 0.0049).exp()
    travel = (v[:, 0] / speed.clamp_min(0.065)).clamp(-0.5, 1.2)
    straight = (-err[:, 1].square() / 0.007 - err[:, 2].square() / 0.64).exp()
    walk = (
        0.18 + 0.56 * travel + 0.52 * speed_match + 0.12 * straight + 0.12 * yaw.cos()
    )
    still = (
        0.28
        + 0.62 * (-v[:, :2].square().sum(1) / 0.0016 - v[:, 2].square() / 0.16).exp()
    )
    return upright * torch.where(speed > 0, walk, still)


def rising(height, up, load, spin):
    lift = ((height - 0.025) / 0.155).clamp(0, 1)
    align = ((up + 1) * 0.5).clamp(0, 1)
    support = (load / 5).clamp(0, 1)
    return (
        0.3 * lift
        + 0.35 * align
        + 0.25 * lift * align
        + support * lift * align.square() * (1.0 + 0.25 * (-spin.square()).exp())
    )
