"""Bounded extension of Sense25. No change to the actor, training task, or optimizer state."""

from paired import (
    Many,
    settings,
    ORDER_SEED,
    ACTOR,
    CRITIC,
    PRACTICE,
    LIMIT,
    WORLDS,
    BATCH,
    S,
    Q,
    torch,
    load,
    save,
    dump,
    optimizer,
    cpuopt,
    fingerprint,
    headroom,
)
from pathlib import Path
import fcntl, json, math, sys, time, shutil

GOAL = 250_000_000
STOPS = [math.ceil(i * 1_000_000 / BATCH) for i in range(50, 251, 25)]
END = STOPS[-1]
OUT = S / "sense250"


def validate(ck, meta, rates):
    assert (
        ck["meta"] == meta
        and LIMIT <= ck["i"] <= END
        and ck["steps"] == ck["i"] * BATCH
    )
    assert len(ck["exposure"]) == 32 and set(ck["exposure"]) == {ck["steps"] // 32}
    assert all(torch.isfinite(v).all() for v in ck["agent"].values())
    for key, num in [("actor", ACTOR), ("critic", CRITIC)]:
        opt = ck[key]
        assert opt["state"] and opt["param_groups"][0]["lr"] == rates[key]
        for row in opt["state"].values():
            assert int(row["step"]) == num * ck["i"] and all(
                torch.isfinite(row[x]).all() for x in ("exp_avg", "exp_avg_sq")
            )


def extend_order(g):
    rng = torch.Generator().manual_seed(ORDER_SEED)
    total = END * ACTOR * PRACTICE
    count = g.practice_bank.count
    order = torch.cat(
        [torch.randperm(count, generator=rng) for _ in range(math.ceil(total / count))]
    )[:total]
    order = order.reshape(END, ACTOR, PRACTICE).cuda()
    assert torch.equal(order[:LIMIT], g.order)
    g.order = order


def run(block):
    assert block > 0 and BATCH == 98304 and LIMIT == 255
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    src = S / "sense"
    path = OUT / "resume.pt"
    meta = settings("sense")
    PARENT = fingerprint(src / "resume.pt")
    (Q / "sense250").mkdir(exist_ok=True)
    assert json.loads((src / "status.json").read_text())["done"]
    parent = load(src / "resume.pt")
    assert parent["i"] == LIMIT
    rates = {k: float(parent[k]["param_groups"][0]["lr"]) for k in ("actor", "critic")}
    validate(parent, meta, rates)
    first = "net-025067520.pt"
    if not (OUT / first).exists():
        shutil.copyfile(src / first, OUT / first)
    assert fingerprint(OUT / first) == fingerprint(src / first) and all(
        torch.equal(v, parent["agent"][k]) for k, v in load(OUT / first).items()
    )
    ext = dict(
        parent=PARENT,
        source=parent["steps"],
        goal=GOAL,
        steps=END * BATCH,
        marks=[i * BATCH for i in STOPS],
        runner=fingerprint(Path(__file__)),
        rates=rates,
        policy="constant terminal learning rates and exploration; fresh episodes at slice boundaries",
    )
    if path.exists():
        ck = load(path)
        assert ck["extension"] == ext == json.loads((OUT / "config.json").read_text())
        validate(ck, meta, rates)
    else:
        ck = parent
        dump(OUT / "config.json", ext)
    if path.exists():
        assert all(
            torch.equal(v, ck["agent"][k])
            for k, v in load(OUT / f"net-{ck['steps']:09d}.pt").items()
        )
        dump(OUT / "status.json", ck["status"])
    if ck["i"] == END:
        return
    target = min(i for i in STOPS if i > ck["i"])
    g = Many(ck, WORLDS)
    extend_order(g)
    assert (
        g._iter == ck["i"]
        and g.nstep == ck["steps"]
        and g.exposure.tolist() == ck["exposure"]
    )
    assert all(torch.equal(v.cpu(), ck["agent"][k]) for k, v in g.state_dict().items())
    assert torch.equal(
        g._model._action_dist._logstd_net.cpu(),
        parent["agent"]["_model._action_dist._logstd_net"],
    )
    for k in rates:
        opt = optimizer(g, k)
        assert float(opt.param_groups[0]["lr"]) == rates[k]
        for i, state in opt.state_dict()["state"].items():
            assert all(
                torch.equal(state[x].cpu(), ck[k]["state"][i][x])
                for x in ("step", "exp_avg", "exp_avg_sq")
            )
    print(
        "RESUMED",
        g.nstep,
        "next",
        target * BATCH,
        "Adam moments, counters, exposure, policy and rehearsal prefix verified",
        flush=True,
    )
    t0 = time.monotonic()
    for j in range(block):
        t = time.monotonic()
        try:
            g.roll()
        except AssertionError as exc:
            if "contact/constraint capacity exceeded" not in str(exc):
                raise
            bad = torch.where(g.w.over != 0)[0].tolist()
            assert bad
            event = dict(
                steps=g.nstep,
                iteration=g._iter + 1,
                worlds=bad,
                motions=[meta["motions"][k % 32] for k in bad],
                error=str(exc),
                time_ns=time.time_ns(),
            )
            dump(Q / "sense250" / f"failed-{event['time_ns']}.json", event)
            print("REJECTED", event, flush=True)
            raise SystemExit(75)
        stats = g.optimize(j == 0)
        elapsed = time.monotonic() - t
        stop = g._iter == target or j + 1 == block or time.monotonic() - t0 >= 235
        commit = True
        row = dict(
            per_clip=g.nstep // 32,
            steps=g.nstep,
            goal=GOAL,
            iterations=g._iter,
            done=g._iter == END,
            committed=commit,
            milestone=g._iter == target,
            actor_lr=rates["actor"],
            critic_lr=rates["critic"],
            sps=BATCH / elapsed,
            free_mib=headroom(),
            **stats,
        )
        if commit:
            state = {k: v.cpu() for k, v in g.state_dict().items()}
            snap = dict(
                meta=meta,
                extension=ext,
                exposure=g.exposure.tolist(),
                steps=g.nstep,
                i=g._iter,
                actor=cpuopt(g, "actor"),
                critic=cpuopt(g, "critic"),
                agent=state,
                torch=torch.get_rng_state(),
                device_rng=torch.cuda.get_rng_state(),
                status=row,
            )
            validate(snap, meta, rates)
            assert torch.equal(
                state["_model._action_dist._logstd_net"],
                parent["agent"]["_model._action_dist._logstd_net"],
            )
            save(OUT / f"net-{g.nstep:09d}.pt", state)
            save(path, snap)
            dump(OUT / "status.json", row)
        dump(OUT / "live.json", row)
        print(json.dumps(row), flush=True)
        if stop:
            break
    final = load(path)
    validate(final, meta, rates)
    assert final["steps"] == g.nstep and not g.w.over.any()
    print("commit", g.nstep, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
