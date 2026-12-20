# Command 02: longer walks, stopping and floor recovery

Simulation research only. No live lab changes or hardware commands. The walking models are recurrent command policies with the same inputs and architecture as [Command 01](COMMAND.md). The 225M teacher is not used in these rollouts or at inference. All actions come from the student. No clock, gait generator, reference poses, stop routine or scripted recovery.

## Replay the packaged experiment

Use the [CPU setup](../simulation/README.md) from the root of the extracted archive. `brake` is the stopping experiment, `walk` the longer-walk checkpoint, `rise` an unsuccessful recovery specialist. The initial actor for the walking experiment is included under `transfer-01`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python training/gpu/endurance.py walk training/runs/cmd02-brake/actor-0012.pt --seed 192236 --reps 16 --save --out work/native
python training/gpu/endurance.py stop training/runs/cmd02-brake/actor-0012.pt --seed 64157 --reps 6 --out work/stops
python training/gpu/command_replay.py training/runs/cmd02-walk/actor-0144.pt --request .10 0 0 --ticks 1500
```

The last command is a single-lane first-fall benchmark. Its forward walk lasted 15.48 seconds. The native batches below use `tick_continuous`, which continues stepping after a fall and records the first failure separately. Tiny numerical differences between batch sizes, devices and builds can change later contacts. The videos use actual 50 Hz transforms from the unperturbed rows of the 12-second native batch. No pose interpolation or acceleration. `pilot/Stop.mp4` compares forward and stop on the same final braking actor. `pilot/Command-02.mp4` compares Command 01 and the PPO walker. The video and saved nominal traces are not fed into inference.

## Procedure

Using the [training setup](README.md) and Command 01 parents, in a clean checkout:

```sh
python training/gpu/continuation.py walk 144
python training/gpu/continuation.py rise 96
python training/gpu/brake.py
python training/gpu/command_eval.py --runs cmd02-walk --updates 144
python training/gpu/command_eval.py --runs cmd02-rise --updates 96
python training/gpu/command_eval.py --runs cmd02-brake --updates 12
```

PPO: 1,536 worlds, 32 ticks per rollout batch. Walk used 12 batches per episode (7.68 s), 144 batches total, 6,912 optimizer steps and 7,077,888 transitions. Rise used four batches per episode, 96 total, 4,608 optimizer steps and 4,718,592 transitions. Neither ends episodes at falls. The walker starts from `transfer-01/actor-0006.pt` and the recovery specialist from `field-mixed/actor-0064.pt`. Critics and optimizers start fresh. Training checkpoints include the CUDA RNG and commit at episode boundaries. Do not rename checkpoint directories. The walking run used the exact `continuation.py` in `pilot/walk-source/` (commit `4c9b9a5`); the only later change to that file initializes a recovery-only tick counter. To resume the archived walker use its matching source in an isolated checkout. Do not bypass provenance checks. The other runs use the current code.

The first pilot rejected a likelihood mismatch before optimization. Running the recurrent kernels with TF32 disabled fixed replay consistency without changing the tolerance. The recovery pilot also rejected its first batch because a reset-pose index was counted as elapsed time. The fix separates the two. Both runs were restarted from the original parents and exercised checkpoint resume.

Walking checkpoints were ranked on four development cases per task (seed 32291) by non-idle successes, then overall successes, then capped consecutive-trial swing counts. Update 144 ranked first and was also the final checkpoint. No recovery actor was merged. After finding that stopping had regressed, the separate braking experiment used 12 population rounds of 128 variations across 12 scenarios, 320 physical ticks each (5,898,240 transitions, not PPO). The search adjusts the first layer's forward-command column and bias together, keeping its response to the normalized +0.10 m/s request unchanged up to rounding. Parameters are folded into ordinary weights. No new control logic or model selection at runtime. It trains only on flat ground. The fixed four-second stop is included in the training schedule; the varied timing probes are more informative about generalization.

## Measured outcomes

Native 12-second suite: one nominal run plus 15 matched variations of friction, torque and push, seed 192236. The nominal case overlaps development. This is one training seed, not an independent test of model families. The same scenario seed was reused to compare the braking follow-up.

| Task | Command 01 | Walk | Brake |
|---|---:|---:|---:|
| Forward, .10 m/s | 0 | 15 | 15 |
| Forward, .085 m/s | 0 | 0 | 5 |
| Forward, .115 m/s | 0 | 13 | 4 |
| Idle | 16 | 16 | 16 |
| Stop at four seconds | 13 | 0 | 15 |
| Start after two seconds | 0 | 16 | 16 |
| Stop and restart | 0 | 0 | 1 |
| Waypoint 400 mm ahead | 0 | 0 | 2 |

A forward pass requires no fall, forward travel between 50% and 150% of requested distance, under 200 mm lateral drift, both feet contributing to at least four measured forward swings total, more than 100 mm progress in the last three seconds and another swing in that interval. A swing requires at least 100 ms unloading below .05 N, over 2 mm clearance, over 10 mm advance and recontact. A stop needs a walk first, then under 50 mm additional drift measured from one second after the stop command through the end. It does not imply stopping within 50 mm of the command location. The delayed-start, restart and waypoint gates are in `gpu/endurance.py`.

Separate stop timing sweep: 12 times between 2.22 s and 5.96 s, six physical variants each. Passes were 15/72, 22/72 and 26/72 respectively. Timing matters. The braking actor is not a blanket improvement across speeds. On the existing six-second GPU suite the forward task went from 3/64 to 37/64 for both new walking actors. No successful recoveries from the floor in 64 native or 256 GPU recovery probes. Recovery has not been demonstrated and must not be distilled as if solved. Zero self-contact flags on the featured forward traces do not certify detailed CAD clearance.
