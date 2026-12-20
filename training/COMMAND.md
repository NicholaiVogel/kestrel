# Command 01: a first walk without reference input

Research branch. Not a hardware controller. This experiment does not change the existing Sense models or the public lab.

## Replay the packaged pilot

From the root of the extracted archive, use the Linux environment from `simulation/README.md` with `simulation/requirements.txt`, a C++17 compiler and OpenMP. The six-second CPU benchmark stops at the first fall flag. Unlike the browser, this is a score, not a continuous interactive session.

```sh
python training/gpu/command_replay.py training/runs/transfer-01/actor-0006.pt --request 0.10 0 0 --save replay.npz
python training/gpu/command_replay.py training/runs/transfer-01/actor-0006.pt --request 0 0 0 --ticks 600
```

Inputs: forward m/s, left m/s and yaw rad/s in the robot's heading frame. The 96-state recurrent policy sees 97 feedback values and these three commands. The outputs are 20 normalized motor targets. World state is used for evaluation, the training critic and reward, not supplied to the actor. A waypoint adapter can turn a world-space offset and orientation into the same three commands. No live controls or mission planner are deployed. The policy has not demonstrated reliable speed selection, turns or recovery.

## Reproduce training

Use a fresh Kestrel checkout containing this branch and follow the GPU setup in `training/README.md`. The original simulation imports still load the repository's default motion bank, but command rollouts start from a rigid rest pose or one of four rotations of it, not a motion sample. Training uses the original actuator and sensor kernels. Keep experimental outputs separate from published models. The following commands expect empty run directories except on PPO resume.

```sh
python training/gpu/test_command.py
python training/gpu/test_field.py
for mode in flat mixed; do
  python training/gpu/command_train.py --name field-$mode --mode $mode --updates 64 --worlds 1536
done
python training/gpu/command_eval.py --runs field-mixed --updates 0
python training/gpu/command_eval.py --runs field-mixed field-flat --updates 64
python training/gpu/transfer.py
python training/gpu/command_eval.py --runs transfer-01 --updates 6
```

Both PPO arms start from identical weights and share pushes, command sampling, occasional 20 ms command delay and ground starts. The mixed arm additionally varies flat, inclined, ridged and friction conditions. Recovery starts use flat ground in both arms. The curriculum goes up to 4 degrees, 1–5 mm raised strips, and sliding friction 0.36–1.30. Strips begin ahead of the robot, so a stationary robot may never encounter one. The mixed and flat results are from one seed. PPO uses 128-tick episodes (four recurrent chunks), bootstraps time limits, never terminates on a fall or self-contact, and commits after every episode. The 64 updates per arm are rollout batches, each with 48 optimizer steps. Resume with the same arguments and a larger multiple of four. The pilot exercised resume at update four.

The transfer experiment is deliberately narrow. For training only, Sense225 follows `08_04` and the mixed policy supplies idle examples. Six rounds collect teacher labels on a mixture of teacher and student states, varying the handoff time and masking samples after a fall. The student sees a 0.10 m/s command or zero, not the teacher's motion or phase. No synthetic examples entered either arm. The final student was evaluated, not the best-looking intermediate model.

## Interpretation

Each evaluation uses 64 cases per command, 300 decisions at 50 Hz. This is a diagnostic suite, not independent statistical replicates. Initial standing commands see four surface groups. A fixed seed supplies matched perturbations; the first group is unpushed. Idle requires no fall, under 25 mm drift and under 0.2 rad net yaw. Translation requires no fall, 50–150% of requested displacement projected onto the command axis and at least 100 ms unloading on each foot. It does not guarantee accurate heading. Waypoints require staying within 30 mm for the last half second. Ground recovery requires standing for the last second. Read `probe-*.json` for per-case counts. Mean reward and upright fraction alone are not motion success.

| Model | Idle | Forward | Waypoint | Get up |
| --- | ---: | ---: | ---: | ---: |
| Initial | 59/64 | 0/64 | 0/64 | 0/256 |
| Flat PPO | 62/64 | 0/64 | 0/64 | 0/256 |
| Mixed PPO | 63/64 | 0/64 | 0/64 | 0/256 |
| Mixed + teacher transfer | 61/64 | 3/64 | 0/64 | 0/256 |

Native CPU forward replay: 443.9 mm forward at 4.00 s, 23.5 mm left, fall flag at 5.92 s. Six alternating forward swings, measured as unloading below 0.05 N for at least five samples with positive clearance and forward displacement. The last landing is after 4.00 s. No simulated self-contact during this trace; no detailed CAD clearance certification. A network can memorize a rhythm in recurrent state. This does not establish generalization to arbitrary commands.

## Motion data experiments

After the original motion bank is built, run `python training/sim/diversity.py --size 16`. The output is a proposed training list, not an edit to the corpus. It minimizes mean nearest-representative distance on standardized motion summaries inside the training split. Compare with the median of 256 random subsets of equal size. This metric is not a locomotion benchmark.

`python training/sim/soma_import.py clip.bvh training/runs/candidate.npz` accepts full SOMA BVH files in cm. For Kimodo SOMA30 with metric `posed_joints`, use `python training/sim/soma_import.py clip.npz training/runs/candidate.npz --fps 30` with the actual recording rate. This is an offline landmark conversion, not generator inference or a live controller. Axial orientations are approximate. Ankle feasibility checks are necessary but not sufficient: inspect continuity, other joint limits, root trajectory, collisions, source terms and train/test isolation before enrolling any candidate. Neither third-party example nor generator is bundled.
