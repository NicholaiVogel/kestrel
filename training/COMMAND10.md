# One 10

[Early snapshot](https://kestrel-lab.pages.dev/?drive=1&model=10) · [Setup and data](README.md)

The only controller is [One](gpu/one.py). At 50 Hz it reads 97 sensor and motor-history values, a three-axis velocity request and its own 64-value memory. It returns 20 joint targets and new memory. The training value estimate is one extra row of the same projection. It is stripped on export. No clip, clock, fault ID, terrain class, expert selection, brake, recovery switch or auxiliary policy drives a motor.

This is the Sense architecture, not the old checkpoint. The same attention block is used three times per tick. Four current joint-state groups take the place of four reference poses. Intent, joint and body tokens complete the seven-token sequence. A GRU carries history between ticks. The browser uses the existing Sense CPU and WebGPU implementations. WASD, Q/E, gamepad and waypoint inputs request movement. Shift increases requested translation speed. N applies the simulated shockwave. Falling does not clear memory.

## Run

These commands describe the original run at `2b1b3a8`. On main, `one` now runs the [revised curriculum](COMMAND11.md). The original final checkpoint reached 225,381,088 accepted steps and passed 0/768 command probes.

Use the training environment, CMU library and bank from the [setup](README.md). From the repository root:

```sh
python training/train.py one --one-slice
python training/train.py one
python training/gpu/command_eval.py --runs one --updates 2
python viewer/tools/export_drive.py training/runs/one/actor-0002.pt --folder work/export
```

Use the actual checkpoint number for evaluation and export. The first two commands resume automatically. Data staging and XML compilation are host operations. Motion sampling, corruption, inference, contact physics, sensor integration, scoring, advantages and optimizer updates use CUDA. The CPU launches work, checks errors, logs and saves. Recurrent PPO uses the previous observation history over 32-step chunks, not a new hidden state on every minibatch. Memory lasts the whole 256-tick training episode. Only invalid physics lanes are excluded and reset early. Each checkpoint records dataset, model and training hashes, optimizer state, counts and the episode index for seeded schedules.

## Training distribution

1. [Pretrain](gpu/one_bank.py) on retargeted motion. Draw a mixture of uniform windows and balanced signed motion, quiet and recovery windows. Command labels come from displacement in the pelvis frame and yaw change, not a motion filename. Recovery requests are zero. Add noisy and missing joint readings. The motion data are kinematics, not measurements of contact or thermal behavior. In the first run 772 train takes supplied 23,085 distinct windows out of 23,087 across 14,745,600 frame presentations. Dev normalized motor RMSE: 0.444 to 0.065. Test recordings do not contribute gradients.
2. [Train in physics](gpu/one_train.py) with simultaneous signed commands, releases, reversals, sprint requests, falls, drops, pushes, torque pulses, changing traction, slopes, ridges, temperature and drive failures. Difficulty increases with accepted steps. Keep clean examples and replay human windows during PPO. Ordinary falls keep generating gradients. A contact on the lower-arm hull is not evidence of a successful catch.
3. Intact batches use 3,072 worlds. Two batches in each 16 use 512 worlds with one leg's entire subtree, motors and constraints absent. A missing leg remains missing for the episode. Transient whole-limb drive outages leave the limb attached. The browser runs the intact physical model; it does not simulate topology changes.

## Evaluation

The public preview is an early diagnostic, not a trained walking release. Checkpoint 2, at 1,572,352 accepted transitions, passed none of 768 six-second command probes. Use the full movement and outage tests before promotion. Distinguish passing a command from merely staying upright. `run.jsonl` counts control ticks, not simulator substeps. Its counters are upright, awaiting stable recovery, lower-arm contact, recovery events, moving transfers, hard outage, low grip, strong stimulus, ridge assignment and slope assignment. These are exposure diagnostics, not success metrics. Inspect rejected solver lanes separately. Do not claim physical transfer, reliable standing, running or aerial recovery from these logs.
