# Command 06: a minute on foot

[Drive 06](https://kestrel-lab.pages.dev/?drive=1) · [Drive 05](https://kestrel-lab.pages.dev/?drive=1&model=05)

Hold W with the preset on Idle. Release it mid-step, let the robot settle, then walk again. The small braking network can keep requesting forward motion for up to 320 ms. Space pauses physics rather than asking the robot to balance. This experiment is for simulation, not powered hardware.

## Why the old walk stopped

In the nominal 60 s straight trial, 05 stayed upright but completed just 19 qualifying foot unloads. After 18 s it made almost no progress. Other trials fell. Changing the weights on accumulated motor load alone prolonged walking in a diagnostic sweep, but damaged heading control. In particular, the old nominal straight trial failed before the simulated thermal torque derating threshold. This implicates feedback sensitivity, not demonstrated hardware overheating.

I optimized the steering projection and the weights that connect 20 heat channels to the recurrent and transition networks. The search starts near a typical walking load and trains at both cold and randomized warm starts. The affine changes are folded into the exported weights. The simulation still integrates and applies the original thermal model, power budget, torque limits, rate limits and contacts. Heat is a dimensionless load proxy, not measured temperature. Neither an animation clock nor a motion clip supplies the walk.

The range search ran 12 rounds. I selected the round 6 mean before the assessment: 15/15 minute trials on development seed 61803, versus 13/15 for the round 2 mean and 11/15 for the round 6 elite. These are not the assessment results. The selected model used 3,525,120 scheduled transitions (3,382,184 through the first falls). A separate 12-round search on the transition layer alone achieved 28/36 stops and 19/36 restarts on development seed 664391. It is not the released brake.

## What changed in simulation

Matched native MuJoCo tests, seed 806655. Each course includes a nominal run and nine matched variations in friction, torque and a short push. Nominal settings recur across development and assessment. These are known commands, not unseen tasks or independent training seeds.

| 60-second course | 05 | 06 |
| --- | ---: | ---: |
| Straight | 0/10 | 10/10 |
| Left / right continuously | 0/20 | 19/20 |
| Reverse turn every 6 s, either first direction | 0/20 | 7/20 |
| Full pass | 0/50 | 36/50 |
| Upright at every tick | 8/50 | 36/50 |

Every 6 s block needs 270–900 mm of body-forward progress, mean absolute heading error below 0.35 rad, three or more alternations among completed foot unloads, and no fall. An unload requires less than 0.05 N for at least five 20 ms samples and over 2 mm ground clearance. This does not prove zero slip. The 06 nominal straight case recorded 88 alternating unloads and 5.218 m of body-forward progress; the pelvis ended at x = 5.293 m, y = −0.101 m. On the original 12 s steering test, 06 regressed slightly: 136/144 versus 138/144 for 05 on this seed. The older report used a different seed.

## Learned release timing

I sampled 384 simulated walk/stop/restart sequences, including curves, and trained a 97→24→1 network to score switching to idle from joint, actuator, IMU and pressure readings. Targets award 0.4 for a stable hold and another 0.6 for a successful restart. The output is a decision score, not a calibrated probability. At each pending release, a score of 0.8 or more selects idle; otherwise the controller can continue straight for at most 16 ticks. Once idle, it cannot start itself. The network never writes individual motor targets. A new walk request cancels the pending release. In the browser, falls, loss of focus and controller disconnect bypass pending braking, and reset clears history. The feature is not a safety interlock.

| 12 s trial | 05 | 06 immediate idle | 06 learned release |
| --- | ---: | ---: | ---: |
| Walk then hold | 50/96 | 67/96 | 83/96 |
| Walk, stop, restart | 26/96 | 42/96 | 65/96 |

Seed 619057, 12 sampled schedules per task, eight conditions each. Timings are measured from the user request, not the delayed decision. Stops require progress, unloads on both sides, no fall, and under 50 mm additional drift after one second settling. Restart must also advance with both feet after resumption. Mean additional delay was 38 ms for stops and 80 ms for restarts. These tests do not bound overshoot from the instant of release. The gate is trained on short nominal histories; repeated long stops and unfamiliar surfaces remain open.

In the seven nominal WASM/CPU waypoint examples, 06 entered six target rings and finished upright inside four, versus seven and three for 05. Map position is used only to send velocity requests. Neither controller rose successfully in 16 ground-start tests per model. There is no get-up routine or automatic reset.

## Reproduce

Use the [simulation environment](../simulation/README.md) at repo root and a fresh output directory. The motor checkpoint is separate from the braking policy. `command_replay.py` alone replays the motor actor, not the release gate.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python viewer/tools/recover_drive.py work/05.pt --course05
python viewer/tools/recover_drive.py work/06.pt
python training/gpu/distance.py work/05.pt work/06.pt --seconds 60 --reps 10 --seed 806655 --out work/long --save
python training/gpu/course_bench.py work/05.pt work/06.pt --reps 16 --seed 806655 --out work/steer
python training/gpu/release_bench.py work/05.pt work/06.pt --reps 8 --seed 619057 --out work/stop
python training/gpu/release_bench.py work/06.pt --gate viewer/public/drive/landing.json --reps 8 --seed 619057 --out work/stop
python training/gpu/endurance.py rise work/05.pt work/06.pt --reps 4 --seed 806655 --out work/rise
(cd viewer && npm ci && npm test && node tests/targets.mjs && node tests/targets.mjs --05)
```

To train a new actor, use the [CUDA training environment](README.md). The original search resumed after round one. Evaluate before promotion: contact dynamics vary across runtimes and batch sizes. To refit the brake for the released motor model, skip the GPU search and use recovered `work/06.pt` as `actor` below.

```sh
python training/gpu/range_train.py range 6 work/05.pt new-range
actor=training/runs/new-range/actor-0006.pt
python training/gpu/landing.py "$actor" work/land.npz
python training/gpu/landing.py work/land.npz work/gate.json --fit
python viewer/tools/export_drive.py "$actor" --landing work/gate.json --folder work/browser
```
