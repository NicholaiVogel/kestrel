# Command 05: steer while walking

[Drive 05](https://kestrel-lab.pages.dev/?drive=1&model=05) · [Compare 04](https://kestrel-lab.pages.dev/?drive=1&model=04) · [Motion lab](https://kestrel-lab.pages.dev/)

Hold W+A, press Space, then switch to W+D after six seconds. No motion clip, gait clock or scripted foot placement. The robot can still fall, particularly when stopping or walking longer than the training window. The simulation keeps running.

## Control

The requested yaw rate accumulates into a desired heading at the 50 Hz control rate. The new input is its wrapped difference from the estimated IMU heading, not the simulator's true orientation. The recurrent walking network and two movement features from 04 stay frozen. A learned 9-to-20 projection combines these features with the rate and heading error. Its contribution is zero at idle, not at straight cruise. Stopping after a turn can therefore reach the unchanged idle policy in a new physical state.

Cross-entropy search trained this projection on CUDA with 128 candidates per generation, nine matched scenarios, randomized switch times and modest pushes. The first six rounds ran 460 control ticks, the next fourteen ran 640. This is 13,501,440 simulated transitions, including time after falls when no more walking reward accrues. No terrain curriculum or new motion data in this experiment.

Selection used native development seed 50121, four repetitions per course, comparing the round 10 mean and means and elites at 12, 15, 17 and 20. Rank by 12 s passes, then 6 s passes excluding the duplicate prefixes of the reversals. The round 17 mean won (34/36, then 24/28) and is the published model. The last round mean passed 131/144 on the separate assessment below.

## Native MuJoCo assessment

Same commands, nominal run plus 15 shared variations in torque, friction and pushes for each case, seed 504985. The nominal case also appears in development. These are repeat tests of known maneuvers, not 144 unseen tasks.

| 12-second test | 04 | 05 |
| --- | ---: | ---: |
| Straight with heading constraint | 0/16 | 16/16 |
| Turn from rest | 2/32 | 31/32 |
| Start turning at 1.5 s | 6/32 | 32/32 |
| Turn from 1 to 4.2 s, then release | 0/32 | 30/32 |
| Reverse turn at 6 s | 3/32 | 27/32 |
| Total passing | 11/144 | 136/144 |
| Upright throughout | 67/144 | 139/144 |

Each trial requires no fall, forward progress averaging over 45 mm/s and at least four foot unloads involving both feet. Nonzero final heading requests require 50–150% of target and over 25 mm of signed lateral displacement. Straight and reversal trials must finish within 0.35 rad of straight; both halves of a reversal must also accomplish 50–150% of their signed turn. Heading is averaged over the preceding 0.4 s. This allows substantial tracking error. A separate fixed walk-stop-restart test regressed from 8/8 to 6/8. In longer nominal single-world probes the first falls were at 14.60 s straight, 13.92 s left and 15.38 s right.

**Grading correction:** the old straight-line test included a limit on the lateral component of the forward axis. It incorrectly flagged upright turns as falls. Free-running native and browser tests now use height, vertical alignment and non-foot ground contact. The fixed reference benchmark retains its original heading limit. On the round 10 nominal comparison, the fix changed only metric 22, not the simulated states or motor commands. Both columns above use the corrected test.

## Experimental mouse targets

In Orbit, zoom out and Shift-click the floor ahead. The simulator uses its map position to request forward speed and a bounded turn rate, like a joystick. It asks for idle within 80 mm or once the target is behind the requested heading. It does not feed position to the motor network, halt physics, warp the pose or guarantee arrival. Escape cancels. This is not learned path planning or hardware localization.

In the seven nominal WASM/CPU examples in `viewer/tests/targets.mjs`, all seven entered the radius before a fall, but only three stayed upright through 12 seconds and finished in the radius with idle requested by 10 seconds. The older proportional-speed native `endurance.py walk` point test is different: 0/8 for both controllers at 40 mm tolerance. Neither test supports reliable navigation.

## Reproduce

From the repo root in the [CPU environment](../simulation/README.md):

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python viewer/tools/recover_drive.py work/04.pt --arc
python viewer/tools/recover_drive.py work/05.pt --course05
python training/gpu/course_bench.py work/04.pt work/05.pt --seed 504985 --reps 16 --out work/test --save
python training/gpu/command_replay.py work/05.pt --ticks 3000 --request .10 0 .12
python training/gpu/endurance.py walk work/04.pt work/05.pt --seed 504985 --reps 8 --out work/transitions
(cd viewer && npm ci && npm test && node tests/targets.mjs --05)
```

For a fresh search use the [training environment](README.md). Run `python training/gpu/course_train.py 20 --source work/04.pt`. The published run resumed after rounds 1 and 10. Resume checks hashes of the source actor and simulation files. Rebuilding a Torch archive can change its byte hash even for identical tensors. Use `viewer/tools/export_drive.py` with `--folder work/export` to inspect candidates before publication.
