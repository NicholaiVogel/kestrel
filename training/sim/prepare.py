"""Build the frozen motion split from the original bulk archive, never a web crawl."""

from concurrent.futures import ProcessPoolExecutor
import argparse, json, hashlib, re, zipfile, io, contextlib
from primer_codec import P, L, Q, retarget, np


def encode(r):
    path = L / (r["name"] + ".npz")
    if not path.exists():
        with contextlib.redirect_stdout(io.StringIO()):
            retarget(r["name"])
    with np.load(path, allow_pickle=False) as src:
        assert len(src["q"]) == r["frames"] and np.isfinite(src["q"]).all(), r["name"]
        assert hashlib.sha256(src["raw120"].tobytes()).hexdigest() == r["input_hash"], (
            r["name"]
        )
    return r["name"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    with open(args.archive, "rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "4b0fc3a7ba3cbb2aa23948b4cefe7efa45edf864b2b5e00713659a4f2144a591"
        ):
            raise ValueError("Wrong CMU archive. See training/README.md.")
    (P / "raw").mkdir(exist_ok=True)
    L.mkdir(exist_ok=True)
    rows = json.loads((Q / "manifest.json").read_text())["records"]
    fresh = json.loads((Q / "fresh.json").read_text())
    takes = rows + fresh
    assert len({r["name"] for r in takes}) == len(takes) == 909
    with zipfile.ZipFile(args.archive) as z:
        for r in takes:
            name = r["name"]
            subject = r["subject"]
            assert re.fullmatch(r"\d+_\d+", name) and name.split("_")[0] == subject
            for member, local, digest in [
                (r["member"], name + ".amc", r["sha256"]),
                (
                    f"all_asfamc/subjects/{subject}/{subject}.asf",
                    subject + ".asf",
                    r.get("skeleton"),
                ),
            ]:
                raw = z.read(member)
                assert not digest or hashlib.sha256(raw).hexdigest() == digest, member
                target = P / "raw" / local
                if target.exists():
                    assert target.read_bytes() == raw
                else:
                    target.write_bytes(raw)
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, name in enumerate(pool.map(encode, takes), 1):
            if i % 100 == 0:
                print("Verified", i, name, flush=True)
    (Q / "encoded.json").write_text(json.dumps(rows, indent=2))
    print(
        "Verified", len(takes), "takes, including", len(fresh), "additional test walks."
    )


if __name__ == "__main__":
    main()
