# One 11: learn support before scaling the disturbances

[Balance pilot](https://kestrel-lab.pages.dev/?drive=1&model=11) · [One 10 baseline](COMMAND10.md)

Same network, observation vector, memory, motor interfaces and grader. The public snapshot is batch 4. It holds a pose, not a walking release. Press Space without touching the movement controls. Try a shove, then try W. No scripted step or automatic reset.

## What changed

1. Start with [the human-motion pretrain](gpu/one_bank.py), not the end of the previous RL run. Then [practice on the actual free-base robot](gpu/rehearse.py). The examples are a neutral hold and 201 archived motor commands from the training take `08_04` in `experiments/sense-225.npz`. These are data, not a second policy. Training uses real simulator sensor histories, small pushes and varying grip. Some sequences begin on the recording and continue with the learner; the supervised label remains the original command at that tick, not a correction computed for the perturbed state. Stop using labels at the first fall. No recorded commands or time indices enter autonomous evaluation or the viewer.
2. [Reward loaded support](gpu/curriculum.py), height, and signed progress along the requested velocity instead of rewarding a swing simply for staying airborne. Weight a landing by velocity agreement and low slip. Penalize drift on release from the stop location, not from the origin. The policy cannot see any of these scoring variables. Actual falls remain nonterminal.
3. Advance training only on fresh four-second development rollouts, initially and every four batches. Use the same 144-lane check each time with graded lateral pushes. It is a small curriculum check, not an independent test. Require 80% idle, then 45% forward, then 30% in each other axis, 25% stop, and finally 15% recovery from each ground start. Promotion is permanent. Lower scores can delay the next stage, but cannot reassign the current one. Easier examples stay mixed into training. The hard share of intact training starts at 10%, then 14%, 24%, 40%, 60% and 82%. At every stage the hard lanes can combine full disturbances, falls, faults, rapid input changes, launches and uneven terrain. Reduced-body batches begin at stage 3. Other lanes rehearse prerequisites. The new run also uses smaller exploration and optimizer steps.

## Evidence

For a forward request, discounted return through the first 32 ticks was 56.11 for the recorded walk vs 52.88 for holding still with the original formula. The new formula gave 60.65 vs 46.96. The replay stayed up for 201 ticks and made six alternating transfers. Over the full replay both objectives already favored walking. These are within-objective diagnostics before common reward scaling, not evidence that a new controller walks.

Independent six-second probes: each case has 64 trials, including flat ground, slopes, bumps and different grip. A pass requires performing the request, not just avoiding a fall.

| Checkpoint | Idle | Forward | Other commands and recoveries | All |
|---|---:|---:|---:|---:|
| Original One 10, 225,381,088 accepted RL steps | 0/64 | 0/64 | 0/640 | 0/768 |
| One 11 after physics rehearsal, before PPO | 58/64 | 0/64 | 0/640 | 58/768 |
| One 11 after 786,432 accepted RL steps | 58/64 | 0/64 | 0/640 | 58/768 |

The first gain precedes the new PPO reward. These runs are not an equal-budget ablation. In particular, remaining nearly stationary when asked to turn is a failure. No claim of physical transfer.

## Reproduce

Use the [training setup](README.md) and prepared motion data. `python training/train.py one --one-slice` runs pretraining, rehearsal and eight PPO batches at 3,072 worlds for a new run. The pilot used 768 worlds and the following commands from the repository root, with an empty `training/runs/ladder-first` directory and the original `training/runs/one-data/init.pt`:

```sh
python training/gpu/test_curriculum.py
python training/gpu/rehearse.py --name ladder-first --rounds 4
for n in 1 3; do
  python training/gpu/one_train.py --name ladder-first --bridge training/runs/ladder-first/bridge.pt --worlds 768 --slice "$n"
done
python training/gpu/command_eval.py --runs ladder-first --updates 0
python training/gpu/command_eval.py --runs ladder-first --updates 4
python viewer/tools/export_drive.py training/runs/ladder-first/actor-0004.pt --ladder --folder work/export
```

Run names and world counts must match on resume. The gate, optimizer, actual sample count and input hashes are checkpointed. Each batch starts with new physics and a deterministic seed, not a snapshot mid-fall. The exported model contains no value row. Use the public snapshot to compare deployed behavior; repeated GPU training is not guaranteed bit identical.
