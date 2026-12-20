"""Report paired counts by weather block, not hundreds of independent random draws."""

import argparse
import json
from pathlib import Path


def compare(paths):
    rows = [json.loads(p.read_text()) for p in paths]

    def key(r):
        return tuple(
            r[k] for k in ("case", "rep", "servo", "second", "on", "off", "grip")
        )

    keys = list(map(key, rows[0]))
    assert len(keys) == len(set(keys)) and all(list(map(key, x)) == keys for x in rows)
    assert all(not r["pre"] for x in rows for r in x), (
        "a lane already fell before the intervention"
    )
    blocks = sorted({r["rep"] for r in rows[0]})
    assert len(keys) == 81 * len(blocks)
    clean = {
        i
        for i in blocks
        if all(
            any(r["case"] == "clean" and r["rep"] == i and r["passed"] for r in x)
            for x in rows
        )
    }
    print("order:", [p.stem for p in paths])
    print("all passed clean:", sorted(clean))
    for case in (
        "clean",
        "short",
        "long",
        "pair",
        "out",
        "temporary",
        "leg loss",
        "any",
    ):

        def match(r):
            if case == "any":
                return r["case"] != "clean"
            if case == "temporary":
                return r["case"] in ("short", "long", "pair")
            if case == "leg loss":
                return r["case"] == "out" and r["servo"] < 12
            return case == r["case"]

        cases = [[r for r in x if match(r)] for x in rows]
        print(
            case,
            len(cases[0]),
            [sum(r["passed"] for r in x) for x in cases],
            "common clean blocks",
            [sum(r["passed"] for r in x if r["rep"] in clean) for x in cases],
        )
        if case == "any":
            print(
                "by block",
                [
                    [sum(r["passed"] for r in x if r["rep"] == i) for i in blocks]
                    for x in cases
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="+")
    compare(p.parse_args().results)
