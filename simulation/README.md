# Replay the walk

Linux, CPython 3.12, a C++17 compiler with OpenMP. Run from the repository root. The demo uses CPU inference and builds the physics bridge in a temporary directory. It does not need CUDA, Blender or the training dataset.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r simulation/requirements.txt
python simulation/walk.py --save work/walk.npz
```

`--model 225` runs the earlier checkpoint. `--check` compares every pose and command to the corresponding recorded trace. Contact trajectories can diverge across processors, compiler versions and math kernels. A mismatch means the run did not reproduce the recorded trajectory within tolerance.

`request.npz` contains the desired motion features, neutral pose and plant settings. The actor gets a 184-value motion request, 13 time features, 98 feedback values and its own 64-value memory. It returns 20 motor targets and the next memory state. Each 20 ms decision spans 20 physics steps. Recorded poses never drive the simulation.

`Inertial.xml` takes torques. `batch.cpp` models slew, filtering, deadband, speed-dependent torque, a power budget, thermal state and sensor sampling. These are engineering estimates, not measured servo curves. The exported targets are radians, not PWM commands.
