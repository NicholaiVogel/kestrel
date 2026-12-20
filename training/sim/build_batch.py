import mujoco, subprocess, pathlib

p = pathlib.Path(mujoco.__file__).parent
s = pathlib.Path(__file__).parent
subprocess.run(
    [
        "g++",
        "-std=c++17",
        "-O3",
        "-ffp-contract=off",
        "-fopenmp",
        "-fPIC",
        "-shared",
        str(s.parents[1] / "simulation/batch.cpp"),
        "-I" + str(p / "include"),
        str(next(p.glob("libmujoco.so.*"))),
        "-Wl,-rpath," + str(p),
        "-o",
        str(s / "batch.so"),
    ],
    check=True,
)
