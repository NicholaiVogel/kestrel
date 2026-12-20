"""Run a learned controller against the free-base model. No training dependencies."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def build():
    package = Path(mujoco.__file__).parent
    lib = next(package.glob("libmujoco.so.*"))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "kestrel.so"
        subprocess.run(
            [
                os.getenv("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(HERE / "batch.cpp"),
                "-I" + str(package / "include"),
                str(lib),
                "-Wl,-rpath," + str(package),
                "-o",
                str(path),
            ],
            check=True,
        )
        plant = ct.CDLL(str(path))
    plant.init.argtypes = [ct.c_char_p, ct.c_int, ct.c_int]
    plant.selected.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    plant.tick.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
    for function in [plant.init, plant.selected, plant.tick]:
        function.restype = None
    return plant


@torch.no_grad()
def run(which):
    torch.set_num_threads(1)
    policy = torch.jit.load(
        str(ROOT / "models" / f"sense-{which}.pt"), map_location="cpu"
    ).eval()
    plant = build()
    plant.init(os.fsencode(HERE / "Inertial.xml"), 1, 1)
    with np.load(HERE / "request.npz", allow_pickle=False) as src:
        initial, base, features, cfg = [
            np.ascontiguousarray(src[k])
            for k in ("pose", "neutral", "motion", "config")
        ]
    assert (
        initial.shape == (51,)
        and features.shape == (201, 197)
        and cfg.shape == (20,)
        and base.shape == (20,)
    )
    assert cfg.dtype == initial.dtype == np.float64 and features.dtype == np.float32
    v = np.zeros(46)
    sensor = np.zeros(117)
    state = np.zeros(369)
    metrics = np.zeros(98)
    lane = np.zeros(1, np.int32)
    plant.selected(
        lane.ctypes.data,
        cfg.ctypes.data,
        initial.ctypes.data,
        v.ctypes.data,
        sensor.ctypes.data,
        1,
    )
    memory = torch.zeros(1, 64)
    poses = [initial]
    actions = []
    stats = []
    for frame in features:
        feedback = np.concatenate(
            [
                (sensor[13:33] - base) * 2,
                sensor[33:53] * 0.14,
                (sensor[53:73] - base) * 2,
                sensor[73:93] * 2,
                sensor[94:97] * 8,
                sensor[97:100] * 0.35,
                (sensor[100:103] - [0, 0, 9.81]) * 0.07,
                sensor[109:117] * 0.45,
                [cfg[9] / 16 - 1],
            ]
        )
        obs = torch.from_numpy(
            np.concatenate([frame[:184], feedback, frame[184:]]).clip(-5, 5).astype("f")
        )[None, :]
        action, memory = policy(obs[:, :184], obs[:, 184:282], obs[:, 282:], memory)
        command = np.ascontiguousarray(action[0].numpy(), dtype=np.float64)
        if command.shape != (20,) or not np.isfinite(command).all():
            raise ValueError("Invalid controller output")
        plant.tick(
            command.ctypes.data,
            metrics.ctypes.data,
            sensor.ctypes.data,
            state.ctypes.data,
            1,
        )
        poses.append(state[:51].copy())
        stats.append(metrics.copy())
        actions.append(command)
        if metrics[22]:
            break
    return np.stack(poses), np.stack(actions), np.stack(stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["225", "250"], default="250")
    ap.add_argument("--save", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    q, cmd, z = run(args.model)
    dx, dy = (q[-1, :2] - q[0, :2]) * 1000
    print(
        f"Sense{args.model} | {len(cmd)} ticks | {len(cmd) / 50:.2f} s | {dx:.1f} mm forward | {dy:+.1f} mm lateral | self-contact: {int((z[:, 77] > 0).sum())} ticks"
    )
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save, q=q, cmd=cmd, z=z)
    if args.check:
        with np.load(
            ROOT / "experiments" / f"sense-{args.model}.npz", allow_pickle=False
        ) as expected:
            for key, arr in [("q", q), ("cmd", cmd)]:
                np.testing.assert_allclose(
                    arr,
                    expected[key],
                    rtol=0,
                    atol=1e-6,
                    err_msg="Trajectory differs from reference. Check platform and dependency versions.",
                )
        print("All joint states and commands match the reference within 1e-6.")
    elif z[-1, 22]:
        print("Simulation stopped before completing the motion.")


if __name__ == "__main__":
    main()
