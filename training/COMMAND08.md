# Omni 08: train the whole controller

[Drive 08](https://kestrel-lab.pages.dev/?drive=1&model=08) · [Storm 07](https://kestrel-lab.pages.dev/?drive=1&model=07) · [Default drive](https://kestrel-lab.pages.dev/?drive=1)

Simulation only. W/S request forward and reverse, A/D sideways and Q/E yaw. The left and right sticks request translation and yaw. The inputs are simultaneous, discrete and signed. The display shows requests, not measured speeds. A command interface is not evidence of successful motion.

## Two ways to knock it over

In the motion dropdown, choose Hunt and press Space. The opponent waits until one foot loses most of its load. It then pushes along the pelvis velocity, or toward the unloaded side if motion is slow. It waits at least 48 control ticks between attempts, increases the push after each survival and lowers friction briefly on alternate attempts. It stops attacking after a fall. It is a deterministic feedback test, separate from the training adversary. Press R to replay, or take over with movement keys.

N or the orange hazard icon launches an arcade effect. A short force pulse at the torso is integrated by MuJoCo. No direct root transform, scripted tumble, or motor override. The effect runs on physics ticks, so it pauses, steps, resets and rejects duplicate launches while active. It has no relation to real explosive physics. Reduced-motion mode suppresses the camera punch-out, spark cloud and glow. This is a stress gag, not a survival requirement and not part of the PPO score.

## Training

1. Warm-start the encoder, GRU and motor layers from the 06 motor model. Feed signed translation and yaw to the encoder and learn a separate projection of motion magnitude, lateral input, yaw and IMU heading error. All parameters including the GRU are trainable. Unlike Storm 07, negative and sideways requests are not replaced by a forward request before the recurrent encoder. The motor readout also uses interactions between commands and two learned features of the network output. There is no motion clip or external gait clock.
2. Run recurrent PPO over 32-tick sequences at 50 Hz, with simulator steps at 1 kHz. The motion critic also sees privileged state, traction and disturbances. The actor does not. On the 1,280 worlds, reserve isolated-direction rehearsal and randomized mixed commands. Ramp the opponent pool from 20% to 46%. Draw shoves, wind, low grip, reversals, stop chatter, gusts, combined attacks and short hard impacts. Update a moving estimate of early falls after onset, discounted by sampled cost. Use a softmax mixed with 44% uniform sampling so attacks remain diverse. This learns a distribution over scenarios, not optimal continuous force control. A clean paired sweep in `ambush.py` separately identifies the lowest of five tested levels that produced a fall, if any. This is not a proof of a global minimum.
3. The complete recurrent run reached 304 updates with 8,805,633 live control transitions, 279,346 ice samples, 1,489,282 nonzero-force samples and zero rejected lane chunks. Counts overlap. The final hard-impact sampling weight reached about 25% within the adversary pool. The first attempt inherited inference mode from the source; it failed before the first update. The trainer now explicitly uses train mode and checks sampled likelihood against recurrent replay. One native development test of update 176 encountered invalid acceleration at 2.933 s and failed the time check. That checkpoint is excluded. Neither the solver nor the grading threshold changed.
4. Use update 224 as the common backbone. This development choice preceded the final 304 check. Refine a small directional readout by cross-entropy search in closed-loop physics. Eight learned projections blend by signed intent; all share one recurrent state and no mode resets. Compass trains travel and heading. Foot adds alternating unload and recontact credit. Cross specializes in the five difficult directions using sparse mutation and recombination. Choose projection rows from candidates with identical backbone tensors on two development conditions using `select_compass.py`. The mixture is then graded on separate seeds. This is not end-to-end PPO for all refinement rounds.
5. A separate brake classifier on the intermediate controller regressed from 4/8 to 1/8 on a development stop/start probe. 08 uses immediate idle requests. Neither a brake trained for another model nor a scripted stabilizer is applied.

## What worked

The 8-second native direction suite used seed 818918 with eight conditions per request. The baseline is the raw 07 final motor checkpoint; the braking classifier does not affect continuous commands. Curve requests are 0.10 m/s with ±0.40 rad/s. A pass needs no fall, over 320 mm forward progress, correct signed turn between 1.6 and 4.8 radians, mean heading error below 0.65 radians, alternating foot unloads and mean slip below 35 mm/s. The left and right trials are separate, not two views of one trajectory.

| Task | Storm 07 | Omni 08 |
| --- | ---: | ---: |
| Forward | 8/8 | 8/8 |
| Idle | 8/8 | 8/8 |
| Fast left arc | 0/8 | 8/8 |
| Fast right arc | 1/8 | 6/8 |
| Reverse | 0/8 | 0/8 |
| Strafe | 0/16 | 0/16 |
| Pivot | 0/16 | 0/16 |

Nominal native reverse moved 192 mm backward but recorded only one qualifying foot unload. A left pivot turned about 179° with only right-foot unloads. The right pivot traveled too far, and both strafes carried forward drift. Directional travel is not proof of a controlled gait. Single-world WASM and batched native contact solves differ. See `viewer/tests/omni.mjs` for the browser-side physics check.

On another set of 16 matched schedules per task (seed 839811), the **deployed** 07 + brake and 08 without brake differed substantially. Rapid yaw reversal passed 12 vs 16; repeated stop/start 5 vs 4; turning stop 12 vs 4; ice crossing 12 vs 6; gusts 2 vs 0. Neither passed the combined challenge. A rapid-yaw pass measures balance and continued travel, not hitting every short steering target. Turning stops are evaluated at ±0.12 rad/s with limits on travel, post-release drift and final yaw. Kestrel still needs transition training. 06 remains the default.

The separate attack sweep found a destabilizing impulse in six of eight matched timing/direction groups. The other two survived the tested range. The browser Nuke button is deliberately well outside this curriculum. It is not a holdout test.

## Reproduce

In the [CPU environment](../simulation/README.md), use a fresh output directory:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python viewer/tools/recover_drive.py work/08.pt --omni
python training/gpu/storm_bench.py work/08.pt --reps 8 --seed 818918 --out work/direction --save
python training/gpu/storm_trials.py work/08.pt --count 16 --seed 839811 --out work/stress --save
python training/gpu/ambush.py work/08.pt --out work/ambush
(cd viewer && npm ci && npm test && node tests/omni.mjs)
```

For a fresh run in the [GPU environment](README.md), use `omni_train.py` with the recovered 06 state dict, resume at episode boundaries and replay the independent benchmarks. This run used updates 8, 128 and 304. `compass_train.py` used 36 rounds from the 224 checkpoint, `foot_train.py` used 40 rounds from Compass 24 and `cross_train.py` used 32 rounds from the intermediate selection. `select_compass.py` takes a list of candidate checkpoints, `--bench` pointing at the corresponding two-repetition development JSON files and `--out` for the selected state. Use `viewer/tools/export_drive.py` with `--folder` to inspect a fresh export before publication. The JSON next to each selection records which projection came from which checkpoint. All counts measure simulation, not physical qualification.