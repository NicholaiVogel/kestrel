# Fuse 09: can he lose power mid-stride?

[Run Fuse](https://kestrel-lab.pages.dev/?drive=1&model=09) or [compare Omni](https://kestrel-lab.pages.dev/?drive=1&model=08). Choose Walk and press Space. Environment → Servo outage is available in every drive version. The fault is downstream of inference. The status display knows the disabled channels; the policy does not.

## Result

A single paired training run. The fixed endpoint was update 64 in both arms. Fuse did better than the matching retrain without faults in all eight test blocks. The control also got worse at clean walking. This is evidence for including the curriculum, not evidence that Fuse beats the previous controller.

| Six-second walk | Omni 08 | 09 without faults in training | Fuse 09 |
|---|---:|---:|---:|
| Healthy / 8 | 8 | 6 | 8 |
| One off 80 ms / 160 | 155 | 78 | 153 |
| One off 240 ms / 160 | 133 | 68 | 137 |
| Two off 120 ms / 160 | 133 | 68 | 134 |
| One stays off / 160 | 53 | 25 | 46 |
| All fault tests / 640 | 474 | 239 | 470 |
| Of those: permanent leg loss / 96 | 0 | 0 | 0 |

Conditioning on the six blocks where all three policies passed the healthy walk gives 352, 212 and 352 successes out of 480. This is a sensitivity check, not a replacement for the full result. No lane fell before the intervention. For the 480 temporary cuts, the old policy and Fuse passed 421 and 424. Three additional passes is inconclusive. In permanent loss cases, every pass was an arm or head channel. The leg failures suggest a separate safe-stop objective, not blind continuation.

The side-by-side clip is a selected success, not the typical difference. In block 0, lane 71, both ankle A motors (10, 4) lose drive from 1.92 to 2.04 s. Omni crosses the fall threshold at 3.84 s and Fuse walks through. Both traces use native MuJoCo body transforms, not keyframes.

The separate eight-second directional suite (seed 818918) still gives Fuse 0/8 reverse, 0/16 strafe, 0/16 pivot. It passed 8/8 forward and 8/8 idle, but only 5/8 left arcs and 4/8 right arcs. Upright counts: 60/144 for Fuse, 45/144 for the control and 77/144 previously for Omni. 09 stays opt-in. No special brake model was fitted for 09.

## Design and controls

- `vector_train.py` searches five independent directional adapters around Omni. The new projections use loads, attitude, angular rates and joint differences. Round 21 of a 44-round search initialized both PPO arms. No phase or motion clip feeds the actor.
- `fuse_train.py` trains the entire actor including the GRU, 1,280 worlds, 64 updates, 2,621,440 scheduled control steps per arm. Exploration, terrain, motion commands and disturbance schedules use matching seeds. Attack distribution resets every episode batch so outcomes do not steer the next environment independently. The intact arm creates the same masks and then sets them to one. Different falls mean different effective sample counts. This is one training seed, not a multi-seed reliability estimate.
- Training assignments: 30% intact, 30% brief single cuts, 10% paired, 10% lasting, 10% partial torque (15–60% available), 10% repeated. Onset and duration vary. Fuse saw 2,094,523 active steps, including 114,672 with a complete cut on at least one motor (6,480 with two). Intact saw 2,199,448 active steps. No invalid rollout lanes were reported in either run.
- Warp, native CPU and browser WASM remove active torque before bus allocation and motor heating. The command filter continues tracking, passive drag and linkage constraints remain, and a cut channel cools. This models loss of drive, not a jam, a disconnected sensor, a brownout of the controller, a broken linkage or specific MG90 firmware. The simulation provides joint state and a heat proxy. This is not bench validation or a hardware fault test.
- In `blackout.py`, each block has one healthy lane plus 20 primary channels for each fault type. Within a block each policy shares a single trajectory up to the cut, then branches with a copy of the recurrent state. Grip, onset, optional rotating load and second channel are paired across policies. Simulation runs all six seconds after launch, including after a fall. Repeated lanes within a block are correlated. Do not treat 640 lanes as 640 independent training runs.
- Pass: no fall, over 270 mm forward, over 80 mm progress in the last two seconds, mean slip below 35 mm/s, final lateral offset below 160 mm, absolute mean unwrapped heading over the last 400 ms below 0.5 rad, and both feet must lift and land after onset. A lift needs at least five unloaded samples, less than 0.05 N combined contact and clearance over 2 mm. The outage evaluation is for forward walking only.

## Reproduce

From the repository root in the [training environment](README.md), with CPU MuJoCo for evaluation:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python viewer/tools/recover_drive.py work/08.pt --omni
python viewer/tools/recover_drive.py work/09.pt --fuse
python training/gpu/test_failure.py work/09.pt
python training/gpu/test_blackout.py
python training/gpu/test_vector.py
python training/gpu/blackout.py work/08.pt work/09.pt --reps 8 --seed 9996939 --out work/fault --save
python training/gpu/compare_blackout.py work/fault/work-08.json work/fault/work-09.json
python training/gpu/storm_bench.py work/09.pt --reps 8 --seed 818918 --out work/axis
(cd viewer && npm ci && npm test)
```

`--save` writes native state and fault schedules for block 0 only. Every block has per-lane JSON. The browser shuffle is a repeatable interactive stress test, not a replay of the native benchmark.

Fresh training on a CUDA host with Warp and MuJoCo Warp installed (start with empty run directories, not an older resume):

```sh
python training/gpu/test_blackout_gpu.py
python training/gpu/vector_train.py work/08.pt 21
python training/gpu/fuse_train.py intact 64
python training/gpu/fuse_train.py fuse 64
python training/gpu/blackout.py training/runs/cmd09-intact/actor-0064.pt training/runs/cmd09-fuse/actor-0064.pt --reps 8 --seed 9996939 --out work/new
```

New training runs may differ. Use the published actor for reproducing its score. The experiment archive includes the actual intact checkpoint, shared initialization, per-trial outcomes and training logs.
