"""Audit optimizer counters, matched samples, command drift, motion execution and self-contact."""

from curve import StaticTest, predict
from extend import *
from evaluate import table
import csv

read = lambda f: json.loads(f.read_text())


@torch.no_grad()
def audit(stop):
    folder = S / "sense250"
    ext = read(folder / "config.json")
    steps = [n for n in [ext["source"], *ext["marks"]] if n <= stop]
    assert steps[-1] == stop
    test = StaticTest()
    env, model = make(96, 8, 145913)
    model.eval()
    rows = []
    arm = "sense250"
    ck = load(folder / "resume.pt")
    meta = ck["meta"]
    assert meta == read(S / "sense/config.json") and meta["arm"] == "sense"
    assert (
        ck["extension"] == ext
        and ext["parent"] == fingerprint(S / "sense/resume.pt")
        and ext["runner"] == fingerprint(P / "gpu/scale_sense.py")
    )
    assert (
        ck["steps"] == ck["i"] * 98304 >= stop
        and set(ck["exposure"]) == {ck["steps"] // 32}
        and len(ck["exposure"]) == 32
    )
    for key, num in [("actor", 240), ("critic", 96)]:
        assert ck[key]["state"] and all(
            int(v["step"]) == ck["i"] * num for v in ck[key]["state"].values()
        )
        assert ck[key]["param_groups"][0]["lr"] == ext["rates"][key]
    if stop == 250085376:
        assert (
            ck["i"] == 2544
            and read(folder / "status.json")["done"]
            and len(steps) == 10
        )
    seed = S / "supervised/ready.pt"
    assert meta["source"] == fingerprint(seed)
    model.load_state_dict(load(seed))
    initial = torch.rad2deg(
        torch.cat(
            [predict(model, test, j) for j in torch.arange(len(test.clips)).split(64)],
            1,
        )
    )
    for step in steps:
        path = folder / f"net-{step:09d}.pt"
        bench = Q / "sense250" / f"{step:09d}"
        answer = read(bench / "motion-summary.json")
        r = read(Q / arm / f"{step:09d}" / "result.json")
        assert (
            r["sha256"] == answer["hashes"][arm] == fingerprint(path)
            and r["export_verified"]
        )
        model.load_state_dict(load(path))
        err = torch.cat(
            [predict(model, test, j) for j in torch.arange(len(test.clips)).split(64)],
            1,
        )
        err = torch.rad2deg(err)
        with (bench / "motion-trials.csv").open() as f:
            trials = [z for z in csv.DictReader(f) if z["policy"] == arm]
        with (bench / "fresh.csv").open() as f:
            fresh = [z for z in csv.DictReader(f) if z["policy"] == arm]
        assert len(trials) == 92 and len(fresh) == 19
        a = answer["results"][arm]
        c = r["cold"]
        row = dict(
            arm=arm,
            step=step,
            rmse_deg=float(err.square().mean().sqrt()),
            drift_deg=float((err - initial).square().mean().sqrt()),
            leg_drift_deg=float((err - initial)[:, :, :12].square().mean().sqrt()),
            fixed=r["fixed"]["survived"],
            fixed_event_match=r["fixed"]["matched"],
            fixed_contact=r["fixed"]["contact"],
            footfalls=c["events"],
            strict=c["clear_pass"],
            cold_s=c["elapsed"],
            net_mm=c["travel_mm"],
        )
        for key, subset in [
            ("practiced", trials[:32]),
            ("heldout", trials[32:]),
            ("fresh", fresh),
        ]:
            assert (
                sum(int(v["full"]) for v in subset) == a[key]["survived"]
                and sum(
                    int(int(v["full"]) and int(v["forward_events"]) > 0) for v in subset
                )
                == a[key]["full_and_forward"]
            )
            for field in ["survived", "full_and_forward", "mean_s", "contact"]:
                row[key + "_" + field] = a[key][field]
        assert answer["hashes"]["parent"] == fingerprint(S / "sense/net-025067520.pt")
        if step == ext["source"]:
            assert answer["results"]["parent"] == a
        for group in ("practiced", "heldout"):
            for metric in ("pose_deg", "root_mm", "forward_events"):
                row[group + "_" + metric] = a[group][metric]
        row.update(
            moving_s=r["moving"]["elapsed"],
            moving_pass=r["moving"]["clear_pass"],
            drift_mm=c["drift_mm"],
            matched=c["matched"],
            extra=c["extras"],
        )
        rows.append(row)
    print(rows[-1])
    table(Q / "sense250/curve.csv", rows)
    dump(
        Q / "sense250/results.json",
        dict(
            step=stop,
            actor_updates=stop // 98304 * 240,
            critic_updates=stop // 98304 * 96,
            scores=rows,
        ),
    )


if __name__ == "__main__":
    audit(int(sys.argv[1]))
