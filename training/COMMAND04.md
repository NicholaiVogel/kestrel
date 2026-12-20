# Command 04: experimental steering

[Drive Kestrel](https://kestrel-lab.pages.dev/?drive=1&model=04) · [Motion lab](https://kestrel-lab.pages.dev/)

From rest, hold W and A together and press Space. Try W and D after resetting with R. The steering input requests a curved walk, not an in-place turn. Release A or D to request straight walking. Releasing W requests idle when the preset is Idle. Use Space to pause the simulator. Long turns usually end in falls. This policy is for simulation, not powered hardware.

## What changed

Command 03 stays frozen. The first experiment trained a linear projection of the two signed yaw channels into motor space. The second used two principal components of the frozen policy's output during a fresh simulated straight walk. A learned layer uses the current components and the signed yaw request to modify the motor predictions. These components are not a timeline or a replay. At zero yaw the new contribution is exactly zero. There is still one recurrent neural controller with no reference clip or hard-coded foot movements. It is not trained to follow waypoints or get up.

The two population searches used 7,864,320 and 9,732,096 simulator transitions respectively, excluding evaluation and the projection rollout. They trained on short turns with varied onset, duration and perturbations. The aggressive 0.24 rad/s request was unreliable. On a separate native development set we selected one set of weights per direction and calibrated the command range for 0.12 rad/s. The gains are folded into the model. The UI exposes one speed (0.10 m/s) and a choice of left, straight or right. This is a single experiment, not a continuous-speed or navigation benchmark.

## Native evaluation

Corrected after Command 05: the original straight-line heading limit classified some upright turns as falls. These rows use the continuous fall criterion on the same seed. See [Command 05](COMMAND05.md) for a paired comparison on another seed.

We used a new seed, one nominal run and 15 variations per case, changing friction, torque and pushes. The nominal condition also occurs in development. Six- and twelve-second scores are prefixes of the same trials. Passing requires no fall, at least four foot unloads with both feet represented, positive body-frame progress averaging above 45 mm/s, a sideways offset over 25 mm in the commanded direction and 50–150% of the requested heading change. Heading uses the last 0.4 s mean; this is a broad gate, not precise path tracking. Foot unloads require five samples below 0.05 N and over 2 mm of clearance.

| Turn request | 6 s | 12 s |
| --- | ---: | ---: |
| Left from start | 16/16 | 1/16 |
| Right from start | 15/16 | 3/16 |
| Left starting at 1.5 s | 8/16 | 2/16 |
| Right starting at 1.5 s | 0/16 | 4/16 |
| Left from 1.0 to 4.2 s | 14/16 | 0/16 |
| Right from 1.0 to 4.2 s | 3/16 | 0/16 |

All 32 continuous turns from rest remained upright at six seconds; five remained upright at twelve. Nominal left and right reached approximately +33° and −26° at six seconds. The nominal straight trajectory matched Command 03 exactly, including its heading drift. The original forward test and this heading test have different criteria.

## Reproduce

Use the [CPU environment](../simulation/README.md) and run from the repository root. Browser weights are packed arrays; restoring them does not load a third-party pickle. Choose a new output path.

```sh
python viewer/tools/recover_drive.py work/pilot.pt --arc
python training/gpu/command_replay.py work/pilot.pt --request .10 0 .12 --ticks 300
python training/gpu/arc_bench.py work/pilot.pt --seed 905951 --reps 16 --rate .12 --out work/turns --save
```

For training, use the [CUDA environment](README.md) in a fresh checkout. The browser export also contains the original frozen parent. Output folders are local. Restarts check source and weight hashes. A restored Torch file may have different serialization bytes from the original even when every tensor matches.

```sh
python viewer/tools/recover_drive.py training/runs/cmd03-switch/actor-0192.pt --parent --arc
python training/gpu/steering.py 16
python training/gpu/arc_train.py 18
python training/gpu/calibrate.py actor-0012 actor-0018 elite-0018
python viewer/tools/export_drive.py training/runs/cmd04-dev/pilot.pt --folder work/export
```

The published run resumed each search after round two. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `OMP_WAIT_POLICY=PASSIVE` for native batches. Model export, native development selection and publication are separate steps. Commit the verified binary, manifest and parity vectors together. The Cloudflare Pages build runs the viewer tests before deploying from `main`.
