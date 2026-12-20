"""Run checkpoint evaluation out of process: native MuJoCo lane storage is global."""

from starts import *
from export import Actor
import hashlib


@torch.no_grad()
def score(name, step):
    path = S / name / f"net-{step:09d}.pt"
    out = Q / name / f"{step:09d}"
    out.mkdir(exist_ok=True, parents=True)
    e, g = make(1, 1)
    state = torch.load(path, weights_only=True, map_location="cpu")
    g.load_state_dict(state)
    g.eval()
    g.set_mode(base_agent.AgentMode.TEST)
    result: dict = {
        "step": step,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    policy = torch.jit.script(Actor(g, e).eval())
    torch.jit.save(policy, str(out / "actor.pt"))
    policy = torch.jit.load(str(out / "actor.pt")).eval()
    for mode in ("cold", "moving"):
        v, data = trace(e, g, mode, step)
        result[mode] = v
        np.savez_compressed(out / (mode + ".npz"), **data)
        e.mode0 = mode
        obs, _ = e.reset()
        h = torch.zeros(1, HIDDEN)
        for j, cmd in enumerate(data["cmd"]):
            act, h = policy(obs[:, :184], obs[:, 184:282], obs[:, 282:], h)
            assert np.array_equal(cmd, act[0].numpy())
            obs, _, terminal, _ = e.step(act)
            assert np.array_equal(data["q"][j + 1], e.x[0, :51])
        assert terminal[0]
    result["export_verified"] = True
    e, g = make(len(valid) + 1, 8)
    g.load_state_dict(state)
    x, z, _, lengths = probe(e, g, name, 1.0)
    rows = []
    for i, k in enumerate(np.r_[0, valid]):
        l = int(lengths[i])
        zz = z[:l, i]
        events = landings(zz)
        want = [(j - k, foot) for j, foot in target_events() if k < j <= min(k + 72, N)]
        matched = match(events, want)
        rows.append(
            dict(
                lane=i,
                start=int(k),
                fixed=int(k + 72 <= N),
                ticks=l,
                survived=int(zz[-1, 22] == 0),
                expected=len(want),
                matched=matched,
                extra=len(events) - matched,
                contact=int(np.any(zz[:, 77] > 0)),
            )
        )
    table(out / "starts.csv", rows)
    fixed = [r for r in rows if r["fixed"]]
    assert len(rows) == 185 and len(fixed) == 125
    result["survived185"] = sum(r["survived"] for r in rows)
    result["fixed"] = {
        k: sum(r[k] for r in fixed)
        for k in ("survived", "expected", "matched", "extra", "contact")
    }
    assert result["fixed"]["expected"] == 276
    dump(out / "result.json", result)
    print(
        "EVAL",
        step,
        [
            (
                mode,
                result[mode]["elapsed"],
                result[mode]["events"],
                result[mode]["matched"],
                result[mode]["clear_pass"],
            )
            for mode in ("cold", "moving")
        ],
        result["fixed"],
        flush=True,
    )


if __name__ == "__main__":
    score(sys.argv[1], int(sys.argv[2]))
