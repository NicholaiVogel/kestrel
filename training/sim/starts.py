"""Matched starts. Vary training depth, inference depth or access to previous state; do not prescribe support."""

from evaluate import *


@torch.no_grad()
def probe(e, g, arm, carry):
    g.eval()
    g.set_mode(base_agent.AgentMode.TEST)
    g.carry = carry
    g.reset_state()
    e.mode0 = "cold"
    e.reset()
    n = e.n
    assert len(valid) + 1 == n
    start = np.r_[0, valid]
    e.i[:] = start
    e.q[1:] = start_q[valid]
    e.v[1:] = start_v[valid]
    lib.selected(
        e.ni.ctypes.data,
        e.cfg.ctypes.data,
        e.q.ctypes.data,
        e.v.ctypes.data,
        e.h.ctypes.data,
        n,
    )
    h = e.obs()
    stop = np.zeros(n, bool)
    dur = np.zeros(n, int)
    track = []
    foot = []
    masks = []
    cmds = []
    for j in range(72):
        act, _ = g._decide_action(h, {})
        h, r, end, _ = e.step(act)
        dur += ~stop
        stop |= end.numpy() > 0
        track.append(e.x[:, :51].copy())
        foot.append(e.z.copy())
        cmds.append(e.cmd.copy())
        e.dead[:] = False
        e.i[stop] = np.minimum(e.i[stop], N - 1)
        g.reset_state(torch.from_numpy(np.flatnonzero(stop)))
    return np.stack(track), np.stack(foot), np.stack(cmds), dur
