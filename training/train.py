"""Launch a resumable research stage. Fail closed on errors or no progress."""

from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "pretrain": ("supervised", ["sim/sense_train.py"]),
    "rl": ("sense", ["gpu/paired.py", "sense", "255"]),
    "extend": ("sense250", ["gpu/scale_sense.py", "36"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["one", *STAGES])
    parser.add_argument("--one-slice", action="store_true")
    args = parser.parse_args()
    if args.stage == "one":
        # Stage and rehearse the same network, then resume physical batches.
        def run(*argv):
            subprocess.run([sys.executable, *argv], cwd=ROOT, check=True)

        bridge = ROOT / "runs/ladder/bridge.pt"
        if not bridge.exists():
            run("gpu/one_bank.py", "2400")
            run("gpu/rehearse.py")
        run(
            "gpu/one_train.py",
            "--worlds",
            "3072",
            "--slice",
            "8" if args.one_slice else "1000",
        )
        return
    name, command = STAGES[args.stage]
    file = ROOT / "runs" / name / "status.json"

    def status():
        row = json.loads(file.read_text()) if file.exists() else {}
        return row.get("i", row.get("iterations", 0)), row.get("done", False)

    previous, done = status()
    while not done:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
        current, done = status()
        if current <= previous:
            raise RuntimeError("No committed progress")
        previous = current
        if args.one_slice:
            break
    print(name, previous, "complete" if done else "checkpointed")


if __name__ == "__main__":
    main()