# Train Kestrel

[One 11](COMMAND11.md): `python training/train.py one --one-slice` after the setup and motion bank below. Omit `--one-slice` to train through 225M accepted transitions. [How the single policy works](COMMAND10.md).

## Earlier experiments

For clip-free driving, steering and target tests, see [Command 06](COMMAND06.md). For randomized commands, changing traction and pushes, see [Storm 07](COMMAND07.md). For end-to-end recurrent updates, adversarial scenario selection and directional search, see [Omni 08](COMMAND08.md). For power loss, partial torque and matched controls, see [Fuse 09](COMMAND09.md).

The controller encodes four motion samples plus intent, joint and body tokens. Three passes through a shared attention block feed a 64-state GRU. The network emits all 20 targets. No footstep plan or balance controller runs alongside it.

## Setup

For inference only, use [the CPU replay](../simulation/). Training uses Linux, Python 3.12, CUDA, MuJoCo Warp and the pinned [MimicKit](../NOTICE.md) checkout. Use a separate environment from CPU replay. The reference configuration uses 3,072 parallel worlds on a 24 GB GPU. Run from the repository root:

```sh
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r training/requirements.txt
mkdir -p vendor
git clone https://github.com/xbpeng/MimicKit.git vendor/MimicKit
git -C vendor/MimicKit checkout --detach a2c41528c2a34b638611f6c618e4a59f0e151179
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python training/sim/build_batch.py
```

## Motion data

Download `allasfamc.zip` from the [CMU bulk archive page](https://mocap.cs.cmu.edu/faqs.php), not by crawling individual recordings. `prepare.py` verifies the archive, extracts the manifest members and checks decoded motion hashes. The partition has 772 training, 58 development and 60 test recordings plus 19 separate walking tests. Only training recordings supply gradient updates. `walk32.npz` is the exact 32-motion physics bank with the reviewed episode-start indices.

```sh
python training/sim/prepare.py /path/to/allasfamc.zip
python training/sim/bank.py
python training/sim/polish.py
python training/gpu/gather.py
```

`polish.py` adjusts training targets offline by at most 2° per joint and 5 mm of root lift. The requests and test motions stay unchanged. `gather.py` creates sensor histories with gravity on. It regenerates all windows in one pass through the corpus rather than appending the second batch as in the original experiment. Expect different noise draws. The original bulk archive and generated sensor histories are not in Git.

## Optimization

```sh
python training/train.py pretrain
python training/sim/headcheck.py
python training/train.py rl
python training/train.py extend
```

Pretraining predicts motor commands, masked and future motion, physical state changes, inverse dynamics and near-term falls. Only the controller is exported. The checkpoint is selected by mean per-clip dev motor error. `rl` trains with recurrent PPO and supervised rehearsal to 25M transitions. `extend` continues to 250M at the last learning rates and exploration. These are large jobs. The runner uses checkpointed slices, never counts rejected physics batches and stops on a numerical failure. Re-running a stage resumes at a fresh episode boundary. Do not train with `python -O`: the research code uses assertions to flag invalid runs.

For a short pretraining smoke test, run `python training/sim/sense_train.py --smoke` twice (save, resume). Full training writes under `training/runs/`. To grade your own final checkpoint and export the controller:

```sh
python training/sim/score_scale.py sense250 250085376
python training/sim/long_bench.py 250085376
```

`score_scale.py` replays the exported actor independently and checks its commands and poses. `long_bench.py` compares against your own 25M parent. The [published curve](../experiments/scaling.csv) comes from a single training run. Different hardware and reset boundaries can change the result.
