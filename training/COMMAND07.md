# Storm 07: driving under changing traction and input chatter

[Try 320 with braking](https://kestrel-lab.pages.dev/?drive=1&model=07) · [320 without braking](https://kestrel-lab.pages.dev/?drive=1&model=07&brake=off) · [Development choice: 192](https://kestrel-lab.pages.dev/?drive=1&model=07&step=192) · [Default: 06](https://kestrel-lab.pages.dev/?drive=1)

Simulation only. Request translation with WASD and rotation with Q/E, or use both sticks on a standard gamepad. The readout is **requested** forward / sideways speed in mm/s and yaw in rad/s. A request is not evidence of the corresponding motion. The robot often goes forward on reverse, strafe and pivot requests. It can still fall on rapid key changes. These are research checkpoints, not an upgrade to the default controller.

## Try to break it

In the preset menu, choose Manual · gusts + changing grip, press Space and drive normally. The overlay shows the current friction and horizontal force magnitude. Environmental overrides supersede the base sliders. The floor looks the same when traction changes: the coefficient changes under both feet at once, not in spatially bounded tiles. Automatic alternatives:

- Key spam: alternate forward/release and opposite yaw inputs on different periods.
- Ice patch: start on ordinary ground, switch to μ = 0.04 at 2.4 s, to 1.24 at 4.9 s and back to 0.83 at 6.4 s.
- Combined: cycle through all 27 signed requests in 200 ms intervals with changing grip, rotating wind and short pushes.

The programs repeat every eight seconds without resetting the robot. Press a movement key to take over, R to reset or Space to pause. A fall does not stop time. As on 06, a full release after walking forward can continue a step for up to 320 ms. Independent sideways, reverse and yaw requests do not trigger this delay. The brake is separate from the motor policy.

## Approach and accounting

One PPO run on 1,280 MuJoCo Warp worlds with 1 ms physics and a 50 Hz control loop. The three input axes have independent signs: forward +0.10 or reverse −0.065 m/s, sideways ±0.06 m/s and yaw ±0.40 rad/s. Training mixes full-scale inputs with varying magnitudes, holds, mid-curve releases, restarts and reversals as fast as every control tick. Some worlds stay calm for comparison. Others receive rotating horizontal forces and 40–140 ms impulses, independently randomized grip, warm starts, slopes or small ridges. The difficulty ramps over 80 updates. Both sole pads on each foot and the ground change together. Native and CUDA checks independently verify that mid-run changes alter motion without resetting the simulation.

A frozen 06 recurrent motor network supplies a forward-walking prior for nonzero requests. The new PPO network sees the original 3-axis commands, wrapped IMU heading error, feedback, recurrent features and base outputs. It learns offsets for all 20 motors. The prior clips yaw to its familiar range; the learned branch receives the full requested rate. Surface and external force are available to the critic only. Rewards include body-frame velocity, heading, progress and turn direction; penalties cover falls, foot sliding, self-contact, impacts and command roughness. A forward prior makes it easy to keep walking but appears to bias the new directions. The next experiment should test an unfrozen or direction-conditioned recurrent core rather than assume more disturbance alone will solve that.

The initial pilot encountered an unstable acceleration and constraint overflow during an ice episode. It was discarded. The clean trainer parks already-terminal training worlds out of contact, masks post-fall data and rejects a full lane of the rollout on numerical faults. The live viewer and evaluation never park or respawn a fallen robot. The clean run restarted from 06, resumed after updates 8, 96 and 160, and finished update 320 with 19,200 optimizer steps. Of 13,107,200 scheduled control ticks, 6,542,049 contributed to learning, including 945,577 at μ ≤ 0.041 and 5,362,142 with nonzero external force. There were 69,048 live grip changes, 394,036 live command changes and zero rejected lane chunks. Every signed command combination contributed at least 129,786 samples. Counts overlap. No hardware temperatures, real ice or rail behavior were measured.

The comparison at 192 updates had the most passes among 144, 160, 192, 224 and 256 across the two development suites (seeds 70711 and 71849). The final 320 model is also available because it stayed upright longer on ice. That observation informed the follow-up; it is not a blind checkpoint selection. The 320 brake was fit separately on 384 simulated releases and restarts. On development seed 75631 the brake raised mid-turn stop passes from 7 to 12 of 16 and rapid stops from 1 to 2 of 16.

## Native checks

New paired schedules, seed 731174, 24 trials per row, 8 seconds each. Both deployed controllers use their own learned release policies. The older interface cannot request lateral motion, reverse or pure yaw, so the combined row compares complete systems rather than identical network inputs. A combined pass credits staying up and resuming progress, not tracking every key. Rapid yaw here is ±0.12 rad/s, not the faster 07 preset.

| Test | 06 passed | 320 + brake passed |
| --- | ---: | ---: |
| Steady forward | 24 | 24 |
| Rapid yaw reversals | 23 | 16 |
| Repeated stop/start | 9 | 7 |
| Stop in a turn | 12 | 16 |
| Temporary ice | 12 | 18 |
| Gusts | 5 | 8 |
| Mixed inputs, gusts and traction | 0 | 2 |

A turning stop needs prior forward travel and signed rotation, no fall, under 80 mm excursion from release, under 50 mm drift after the first second, and final heading within 15° of release. Idle timing is measured from the original request. The fixed μ = 0.04 case is identical across lanes; count it as **one** example. Here 06 fell after 0.98 s, while 320 completed 11 unloads but averaged 74.7 mm/s of load-weighted foot slip. It did not pass.

Separate variable-traction test, seed 717657, 24 matched conditions with changing light horizontal forces. Slick friction varies from 0.025 to 0.065. Each trial requires an upright robot, over 350 mm body-forward progress, under 240 mm lateral travel in magnitude, mean absolute heading error below 0.45 rad, at least three alternations of qualifying unloads and under 35 mm/s mean slip. This suite is continuous forward only; the release policy never activates.

| Test | 06 | 192 | 320 |
| --- | ---: | ---: | ---: |
| Dry | 18 | 24 | 20 |
| Cross a slippery patch | 7 | 19 | 19 |
| Stay upright on continuous slick floor | 0 | 7 | 15 |
| Pass all walking criteria on continuous slick floor | 0 | 0 | 0 |

In the separate six-condition direction suite (713444), the raw 320 motor model passed no reverse, strafe or stationary pivot trials. Do not equate input support with locomotion skill.

## Reproduce from the repo root

Use the [native replay environment](../simulation/README.md) for grading and a fresh work directory. The export contains real weights, not saved motion.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python viewer/tools/recover_drive.py training/runs/cmd06-range/actor-0006.pt
python viewer/tools/recover_drive.py work/192.pt --early
python viewer/tools/recover_drive.py work/320.pt --storm
base=training/runs/cmd06-range/actor-0006.pt
python training/gpu/test_weather.py
python training/gpu/traction.py "$base" work/192.pt work/320.pt --out work/grip
python training/gpu/storm_trials.py "$base" --count 24 --seed 731174 --out work/06 --save
python training/gpu/storm_trials.py work/320.pt --count 24 --seed 731174 --gate viewer/public/drive/storm-brake.json --out work/07 --save
python training/gpu/storm_bench.py work/320.pt --reps 6 --seed 713444 --out work/directions
(cd viewer && npm ci && npm test && npm run dev)
```

With the [training environment](README.md), test the GPU plant then start a fresh run. Resume validates source hashes and optimizer counters. Keep the same source file for resumes, even if a restored archive has identical tensors.

```sh
python training/gpu/test_storm_physics.py
python training/gpu/storm_train.py 320 --name my-storm --source "$base"
a=training/runs/my-storm/actor-0320.pt
python training/gpu/landing.py "$a" work/brake.npz
python training/gpu/landing.py work/brake.npz work/brake.json --fit
python viewer/tools/export_drive.py "$a" --landing work/brake.json --folder work/export
```
