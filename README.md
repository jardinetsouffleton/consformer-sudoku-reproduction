# Reproducing ConsFormer on hard Sudoku

This repository reproduces Table 2 of Xu et al. on the full RRN Sudoku test split. Our independent training run solved **11,660 / 18,000 puzzles (64.78%)** by refinement step 2,000 and **1,000 / 1,000 (100%)** on SATNet. The paper reports 65.88% OOD at that budget. The checkpoint in the release comes from our run. [Original paper](https://proceedings.mlr.press/v267/xu25q.html) · [Pinned upstream source](https://github.com/khalil-research/ConsFormer/tree/1479d0e1c01666d5ed395e0071a367aca536788c)

## Compute Canada · train and evaluate on one A100

From an internet-connected Alliance login node for an allocation with full A100 GPUs (for example Narval), run the following. Replace `YOUR_SLURM_ACCOUNT` with the account associated with your allocation.

```sh
cd "$SCRATCH"
git clone --branch v1.0.0 https://github.com/jardinetsouffleton/consformer-sudoku-reproduction.git
cd consformer-sudoku-reproduction
./compute_canada/submit.sh YOUR_SLURM_ACCOUNT
```

The submitter stages the checksummed Sudoku data and the pinned Apptainer image in `$SCRATCH/consformer-sudoku`, then submits **one full A100**, four CPU cores, 32 GB of host RAM and a 48-hour walltime. Allow room in scratch for the container, its downloaded layers and temporary image build files. The batch job checks GPU visibility, trains a fresh model for 5,000 epochs, loads its lowest-ID-loss checkpoint and automatically evaluates all 1,000 ID and 18,000 OOD puzzles through step 2,000. Compute-node execution is offline. [Alliance GPU resource examples](https://helpwiki.sharcnet.ca/wiki/images/1/1d/MIG_MPS.pdf) · [Alliance cluster guide](https://mila-docs.readthedocs.io/en/latest/technical_reference/clusters/drac/)

`sbatch` prints the job ID. Logs are in `$SCRATCH/consformer-sudoku/logs`. Look for `best.pt`, `training-state.pt` and the final `results.json` in `$SCRATCH/consformer-sudoku/runs/JOB_ID/`. The portable training batch starts at 128 puzzles per forward, with gradient accumulation to 512. Both training and evaluation lower their physical batch size on CUDA memory pressure.

You can set `CONSFORMER_WALLTIME` (Slurm time syntax), `CONSFORMER_MICROBATCH`, `CONSFORMER_EVAL_BATCH`, or `CONSFORMER_WORKDIR` before submission. Use a walltime permitted by your allocation. For example, request a smaller physical batch with `CONSFORMER_MICROBATCH=32 ./compute_canada/submit.sh YOUR_SLURM_ACCOUNT`. If walltime expires, resubmit with the **first job's numeric ID** using `CONSFORMER_RESUME=123456 ./compute_canada/submit.sh YOUR_SLURM_ACCOUNT`. The runner saves weights, AdamW state, RNG state and the best ID checkpoint at epoch 10, every 100 epochs and at completion. An interrupted final evaluation restarts from the selected weights.

## Replay on one GPU

On a Linux machine with an NVIDIA GPU, a compatible driver, and GPU-enabled Docker, run:

```sh
git clone --branch v1.0.0 https://github.com/jardinetsouffleton/consformer-sudoku-reproduction.git
cd consformer-sudoku-reproduction
./reproduce.sh
```

The script fetches the pinned PyTorch 2.5.1 / CUDA 12.4 image, the authors' data and our epoch-4,970 checkpoint. It verifies the data archive, six tensors and checkpoint against their SHA-256 hashes. It scores all 19,000 puzzles through 2,000 iterations and prints counts and percentages. Full curves are saved in `work/runs/replay-*/results.json`. The image and data downloads require internet access. Set `CONSFORMER_WORKDIR` to a persistent storage path to keep the cache and outputs there. [Checkpoint release](https://github.com/jardinetsouffleton/consformer-sudoku-reproduction/releases/tag/v1.0.0) · [Data source and hashes](expected/data.json)

On a cluster that provides Python and PyTorch, `python run.py replay` runs directly in the checked-out repository. With Linux, Python 3.11 and an NVIDIA driver compatible with CUDA 12.4, install the reference PyTorch wheel with `python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124`. Native runs save to `runs/` and `cache/` by default. CPU execution is supported by the portable runner and is substantially slower. [PyTorch installation archive](https://pytorch.org/get-started/previous-versions/)

## Train from scratch

| Command | Hardware and behavior |
|---|---|
| `./reproduce.sh reference-train` | Four H100s. Executes the archived training and evaluation driver that produced the reported checkpoint. |
| `./reproduce.sh train` | One visible CUDA GPU is used. Trains for the same 5,000 epochs with gradient accumulation, selects a checkpoint on ID loss, then evaluates both full test splits. |
| `./reproduce.sh train --microbatch 32 --eval-batch 64` | Starts with lower per-forward memory limits. The same optimizer batch, epoch count and refinement budget apply. |

The portable runner starts at 128 puzzles per training forward and 250 per evaluation forward. On a CUDA out-of-memory error during a batch, it discards partial gradients or counts, restores the random-number generator state, halves the physical batch limit, and retries that batch. It retains the smaller limit for subsequent batches. The model, optimizer state, and a single puzzle must fit on the device. A smaller batch saves memory and usually takes longer. A different batch shape, device or training topology can change the stochastic trajectories and final score.

The original code computes three mean-squared errors and divides their sum by batch size a second time. To accumulate a microbatch of size `m` inside a logical batch of size `N`, the portable trainer multiplies the upstream microbatch loss by `(m/N)**2` before backpropagation. It applies AdamW once per logical batch. This also covers the 296-puzzle tail of each epoch. The original four-rank driver scales each rank's loss by its local-to-global batch ratio because DDP also averages the gradients. The tests compare gradients on an uneven split and compare the portable evaluator with the original. Run `python test_adaptive.py`.

## Exact experimental procedure

1. Load the authors' SATNet tensors, files tagged `39_50`, comprising 9,000 training puzzles and 1,000 ID test puzzles. Reserve the 18,000 `47_64_test` RRN puzzles for final evaluation. Read the tensors in their stored order. Keep clues fixed and mark the originally empty cells as eligible for updates.
2. Initialize the upstream Sudoku model with seed 1479. Use seven transformer layers, three heads, width 128, feedforward expansion 128, dropout 0.1, 2D absolute positional embeddings, additive mixing and no relative positional embeddings. Use Gumbel-softmax at temperature 0.1. Before each training example's forward pass, initialize each blank with the softmax of nine independent uniform random draws. Each forward selects a fresh subset of blanks with probability 0.5.
3. Train for 5,000 epochs, one refinement per training example per epoch, with the upstream dedicated Sudoku MSE. Use AdamW with learning rate 0.0001, PyTorch defaults for the other optimizer parameters, and no scheduler. Each epoch has 17 batches of 512 and a final batch of 296, giving 90,000 optimizer updates. Four H100s split each batch into ordered contiguous quarters and average gradients. After model initialization, seed each rank with `1480 + rank`.
4. Every ten epochs, evaluate the current weights on SATNet ID with ten stochastic refinements. Average the two logical batch losses with equal weights, as in the upstream trainer. Keep the checkpoint with the lowest such loss. This selected epoch 4,970. The ID split therefore participates in checkpoint selection. OOD data contributes no training gradients or checkpoint-selection signal.
5. Restore those weights and switch to evaluation mode. Seed the four inference ranks with 2861, 2862, 2863 and 2864. Each takes every fourth puzzle starting at its rank, processes ID then OOD, and batches up to 250 puzzles per rank. Initialize blank cells once and follow a single stochastic refinement trajectory per puzzle. Keep the original clues fixed throughout.
6. At every iteration, take the argmax digit in each cell and test all nine rows, nine columns and nine boxes using the pinned checker. Count a puzzle the first time every unit is valid. The primary metric `solved_by_step` accumulates successes even if a later step disrupts a solution. `solved_at_step` records validity on that single iteration. The portable replay runs the same four logical shards sequentially on one GPU.

## Recorded results

| Iterations per puzzle | Paper-settings ID | Paper-settings OOD | Default-settings OOD |
|---:|---:|---:|---:|
| 10 | 22.50% | 0.24% | 0.00% |
| 200 | 99.90% | 33.17% | 7.66% |
| 500 | 100.00% | 48.10% | 17.22% |
| 1,000 | 100.00% | 57.41% | 26.51% |
| 2,000 | 100.00% | 64.78% | 35.88% |

The default-settings comparison used seed 1479, 3,000 training epochs, and a threshold of 0.7 (30% update probability). All rows measure cumulative solve rate. At exactly step 2,000, 4,995 OOD grids in the paper-settings run were valid (27.75%). The cumulative count was 11,660. These are single-seed results. [Recorded paper-settings counts](expected/paper.json) · [Recorded default-settings counts](expected/defaults.json)

The seven modules in `consformer/` are byte-for-byte copies of the pinned MIT-licensed upstream source. The four-GPU driver in `reference/experiment.py` preserves the original training and evaluation computations. Its progress writer uses plain JSON. The release checkpoint SHA-256 is `8122b67428fedb2e7cc22ddd74c6a6504c1e6b425b2438278060d299fd1ba5ee`. The upstream authors' license is included. [License](LICENSE)
