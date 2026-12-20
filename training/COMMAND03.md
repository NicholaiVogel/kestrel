# Command 03: stopping and restarting

This is a simulation experiment, not a controller for powered hardware. [Drive Kestrel](https://kestrel-lab.pages.dev/?drive=1) runs entirely on the user's machine.

## Try it

Run `python3 -m http.server 4174 --bind 127.0.0.1 --directory viewer/dist` from the extracted archive, then open `http://127.0.0.1:4174/?drive=1`. Use WebGL2 and WebGPU if available. The inference fallback is CPU. Without `?drive=1` the original motion-tracking lab opens instead.

Click the 3D view. Space starts or pauses the simulation. In the default Idle setting, hold W for forward motion and release to request a stop. R resets. The dropdown can also latch a continuous walk. The stop button or S freezes time, which is not the same as requesting zero speed. No directional keys or waypoint control are enabled. A fall does not freeze the simulation. Timing and surface conditions matter; try releasing W with both feet down and again mid-stride.

To rebuild from this repository and the included actor weights:

```sh
python viewer/tools/export_drive.py training/runs/cmd03-switch/actor-0192.pt
cd viewer
npm ci
npm test
npm run dev
```

Open `http://127.0.0.1:4141/?drive=1`. The repository includes the browser export and test vectors in `viewer/public/drive`. Skip the Python export when using the checked-in weights. The command worker loads no motion clip. The tests check the JavaScript implementation against recurrent Torch inputs; WebGPU also checks numerical agreement with CPU when loaded.

## Method

The previous braking actor is frozen inside a larger recurrent network. A new 26,420-parameter head reads its 96 recurrent features and 100 sensor/command inputs. Its contribution is multiplied by one minus normalized forward speed. This protects the learned mapping at exactly +0.10 m/s. It does not freeze the body or clear memory; after a stop the network must resume from the actual state. No gait phase, elapsed time, reference pose or teacher goes into the actor. This is a narrow two-command experiment, not a general velocity controller.

The 1,536-world CUDA run trained for 192 batches, 9,437,184 transitions and 9,216 optimizer steps. The first 12 batches were used to check save/resume. Each episode was 7.68 s; stop requests came at ticks 73–257, and the earliest and latest stop positions used in training were sampled, not prescribed foot placements. The separate balance run used 96 batches, 4,718,592 transitions and 4,608 optimizer steps. It started from the original mixed-terrain idle controller, progressively increasing tilt and including full floor starts. No external lifting force. No recovery weights merged into the driving checkpoint. Reported actors are the final checkpoints, not the best test results.

## Replay and train

Use the Linux CPU setup from `simulation/README.md` for the native probes. All paths below are relative to the repository root. To reproduce training, use the training setup in `training/README.md` with the Command 02 parents. Use a fresh output directory for reproduction: existing `cmd03-*` checkpoints resume with provenance checks. Do not edit earlier checkpoints.

```sh
python training/gpu/test_transitions.py
python training/gpu/phase3.py switch 192
python training/gpu/phase3.py catch 96
python training/gpu/command_eval.py --runs cmd03-switch --updates 192
python training/gpu/command_eval.py --runs cmd03-catch --updates 96
```

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
policy=training/runs/cmd03-switch/actor-0192.pt
base=training/runs/cmd02-brake/actor-0012.pt
python training/gpu/endurance.py walk "$base" "$policy" --reps 16 --seed 192236 --save --out work/walk
python training/gpu/endurance.py stop "$base" "$policy" --reps 6 --seed 64157 --out work/stop
python training/gpu/endurance.py late "$base" "$policy" --reps 6 --seed 70091 --out work/late
python training/gpu/endurance.py restart "$base" "$policy" --reps 6 --seed 133743 --out work/restart
python training/gpu/endurance.py tilt training/runs/field-mixed/actor-0064.pt training/runs/cmd03-catch/actor-0096.pt --reps 6 --seed 70091 --out work/tilt
```

## Results

| Native task | Command 02 brake | Command 03 |
|---|---:|---:|
| Forward, 0.10 m/s | 15/16 | 15/16 |
| Idle | 16/16 | 16/16 |
| Stop after 4 seconds | 15/16 | 16/16 |
| Walk 3 s, idle 3 s, walk 6 s | 1/16 | 16/16 |
| Vary stop time | 26/72 | 43/72 |
| Late stops, beyond training stop window | 42/72 | 47/72 |
| Vary stop and restart times | 25/72 | 46/72 |
| Slow, 0.085 m/s | 5/16 | 1/16 |
| Fast, 0.115 m/s | 4/16 | 7/16 |
| Waypoint | 2/16 | 0/16 |

The 16-run probes use one fixed command schedule per task and physical variations. Each 72-run probe uses 12 schedules with six conditions each. The restart sweep uses a separate seed, requires progress with both feet before and after the stop, no fall, and less than 50 mm additional movement after one second settling until restart. It is not the same gate as the fixed restart check. Multiple comparisons share the original benchmark. These are paired diagnostics from one training seed, not independent replications.

The tilt specialist finished upright with foot support on 37/216 tilt probes, below its initial policy at 43/216. It did not get up in any of the 64 native floor tests or 256 GPU floor tests. It is not used in the live preview. No waypoint, continuous-speed, recovery or hardware-readiness claim is implied.

The 12-second comparison video uses the nominal restart traces at 50 Hz. The first 150 recorded states are identical. The two models receive the same command changes without reset. The videos show simulated state, not the reference animation. The original continuous-forward test remains bit-identical across both native runs.
