"""Training objectives only. No policy branches or extra observations."""

import torch


def reward(
    cmd,
    motion,
    z,
    up,
    load,
    nonfoot,
    trunk,
    slip,
    transfer,
    rise,
    change,
    spin,
    impact,
    drift,
    self_hit,
):
    # Weight bearing, not the pelvis simply passing through an upright pose.
    posture = ((up + 0.2) / 1.2).clamp(0, 1) * ((z - 0.03) / 0.147).clamp(0, 1)
    support = (load / 3.0).clamp(0, 1) * (~nonfoot)
    balance = posture.square() * support
    scale = cmd.new_tensor([0.09, 0.065, 0.48])
    goal = cmd / scale
    v = motion / scale
    # Average velocity over a step. Quasi-stationary or sideways drift earns no directional progress.
    err = (v - goal).square().sum(-1)
    progress = ((v * goal).sum(-1) / goal.square().sum(-1).clamp_min(0.12)).clamp(-1, 1)
    idle = goal.square().sum(-1) < 0.003
    quality = (1 + err).reciprocal()
    landing = transfer * progress.relu() * quality * (1 - slip / 0.08).clamp(0, 1)
    track = torch.where(
        idle,
        1.6 * quality - 0.6 * (drift / 0.04).clamp_max(1),
        1.2 * quality + 1.65 * progress + 2.4 * landing,
    )
    return (
        0.36 * posture
        + balance * (0.85 + track)
        + 3.0 * rise
        - 0.52 * trunk
        - 0.1 * self_hit
        - 2.6 * slip.clamp_max(0.3)
        - 0.05 * spin.clamp_max(6)
        - 0.009 * impact.clamp_max(25)
        - 2 * change
    )


def advance(stage, rates):
    # Minimum performance across required groups prevents forward-only promotion.
    thresholds = (0.80, 0.45, 0.30, 0.25, 0.15)
    if rates[0] < 0.5:
        return max(0, stage - 1)
    if stage < len(thresholds) and all(
        rates[i] >= thresholds[i] for i in range(stage + 1)
    ):
        return stage + 1
    return stage


def schedule(stage, rows, ticks, device):
    """The harder part of the batch is always present. Other lanes rehearse prerequisites."""
    group = torch.rand(rows, device=device)
    hard = group < (0.10, 0.14, 0.24, 0.40, 0.60, 0.82)[stage]
    floor = (group > 0.96) & (stage >= 3)
    axes = torch.tensor(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [-0.065, 0, 0],
            [0, 0.06, 0],
            [0, -0.06, 0],
            [0, 0, 0.4],
            [0, 0, -0.4],
        ],
        device=device,
    )
    ix = torch.randint(2 if stage < 2 else 7, (rows,), device=device)
    ix = torch.where((group > 0.57) & (stage == 0), 0, ix)
    steady = axes[ix].expand(ticks, -1, -1).clone()
    # Teach release from a real moving state. No timing is fed to the model.
    if stage >= 1:
        t = torch.arange(ticks, device=device)[:, None]
        first = torch.randint(78, 160, (rows,), device=device)
        steady[(t >= first) & (t < first + 50) & (group[None] > 0.78)] = 0
    steady[:, floor] = 0
    return hard, floor, steady


@torch.no_grad()
def gate(model, f):
    """Fresh development rollouts. No training samples, grades or carried state leak in."""
    from command_net import heading
    from field import ft

    w = f.w
    ix = torch.arange(f.n, device="cuda")
    case = ix % 12
    goal = ft(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [-0.065, 0, 0],
            [0, 0.06, 0],
            [0, -0.06, 0],
            [0, 0, 0.4],
            [0, 0, -0.4],
            [0.1, 0, 0],
        ]
        + [[0, 0, 0]] * 4
    )[case]
    f.reset((case - 7).clamp_min(0), ix * 0)
    f.cmd = goal
    h = w.pos.new_zeros(1, f.n, 64)
    trace = []
    for i in range(200):
        if i == 55:
            f.external[:, 1, 1] = torch.where((ix // 12) % 2 == 0, 1.0, -1.0) * (
                0.07 + 0.04 * ((ix // 12) % 4)
            )
        if i == 58:
            f.external.zero_()
        if i == 100:
            f.cmd = f.cmd.masked_fill((case == 7)[:, None], 0.0)
        y, h = model(f.obs()[None], h)
        _, ok = f.advance(w.base + y[0, :, :20] * f.scale)
        trace.append(
            torch.stack(
                (
                    ok.float(),
                    w.pos[:, 0],
                    w.pos[:, 1],
                    heading(w.pos[:, 3:7]),
                    *w.flags[:, 2:6].view(f.n, 2, 2).sum(2).unbind(1),
                ),
                1,
            )
        )
    w.check()
    a = torch.stack(trace)
    assert a.isfinite().all()
    xy = a[:, :, 1:3]
    d = xy[-1]
    da = a[:, :, 3].diff(dim=0)
    yaw = torch.atan2(da.sin(), da.cos()).sum(0)
    alive = a[:, :, 0].bool().all(0)
    # Both feet must unload and regain support. Translation must stay on course.
    foot = a[:, :, 4:]
    unloaded = (foot < 0.05).unfold(0, 5, 1).all(-1)
    after = (foot > 0.15).flip(0).cummax(0).values.flip(0)
    steps = (unloaded[:-1] & after[5:]).any(0).all(1)
    distance = (d * goal[:, :2].sign()).sum(1)
    cross = (d * goal[:, :2].flip(1).sign()).sum(1).abs()
    walk = (
        alive
        & steps
        & (distance > goal[:, :2].norm(dim=1) * 2)
        & (cross < 0.09)
        & (yaw.abs() < 0.46)
    )
    turn = alive & steps & (yaw * goal[:, 2].sign() > 0.7) & (d.norm(dim=1) < 0.10)
    idle = alive & (xy.norm(dim=2).amax(0) < 0.025) & (yaw.abs() < 0.2)
    stop = (
        alive
        & steps
        & (xy[99, :, 0] > 0.08)
        & ((xy[-40:] - xy[124]).norm(dim=2).amax(0) < 0.035)
    )
    rise = a[-50:, :, 0].bool().all(0) & (foot[-50:].sum(-1) > 0.3).all(0)
    tests = [idle, walk, walk, walk, walk, turn, turn, stop] + [rise] * 4
    rates = [float(v[case == k].float().mean()) for k, v in enumerate(tests)]
    return [rates[0], rates[1], min(rates[2:7]), rates[7], min(rates[8:])], rates
