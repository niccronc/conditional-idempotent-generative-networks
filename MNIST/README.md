# MNIST Training Guide

When starting a training job, `main.py` provides the following options:

### Core Architecture & Training Options
1. `-s` (`--seed`): Random seed (`int`, default `0`).
2. `-ld` (`--latent-dim`): Latent channel dimension (`int`, default `16`).
3. `-id` (`--intermediate-dim`): Dimension of the intermediate latent tensor (`int`, default `512`).
4. `-ed` (`--embedding-dim`): Dimension of the label embeddings (`int`, default `10`).
5. `-lr` (`--learning-rate`): Learning rate of the AdamW optimizer (`float`, default `1e-4`).
6. `-b` (`--batch-size`): Batch size (`int`, default `256`).
7. `-e` (`--num-epochs`): Number of training epochs (`int`, default `100`).
8. `-w` (`--num-workers`): Number of DataLoader workers (`int`, default `0`).
9. `-c` (`--conditioning`): Conditioning mechanism (`channel`, `filter`, or `none` for the unconditional vanilla IGN baseline; default `channel`).
10. `-d` (`--download`): Download MNIST from source if not cached.

### Performance, Loss & Checkpointing Options
11. `--data-root`: Dataset cache directory (default `mnist`).
12. `--out-dir`: Base directory for checkpoints, TensorBoard logs, and sample grids (default `.`).
13. `--strategy`: PyTorch Lightning strategy (default `auto`).
14. `--precision`: Training precision (`auto` selects `16-mixed` on CUDA and `32-true` otherwise).
15. `--resume`: Checkpoint path (e.g. `last.ckpt`) to resume an interrupted run.
16. `--lrec-w`, `--lidem-noise-w`, `--ltight-noise-w`, `--lidem-mismatch-w`, `--ltight-mismatch-w`: Loss term weights (defaults `20.0`, `20.0`, `2.5`, `3.0`, `1.0`).
17. `--num-mismatches`: Number of mismatched labels sampled per real image (`1..9`; default `None` uses all `9`). Setting `--num-mismatches 2` gives a ~3–4× speedup.
18. `--no-clamp-prior`: Disable clamping sampled Gaussian prior noise to `[-1, 1]`.
19. `--sample-every-n-epochs`: Save a dense 5×10 fixed-noise sample grid every N epochs (`0` disables; default `5`).

### Examples (Single-GPU SageMaker Studio Lab T4)
```bash
# Channel-conditioned CIGN (fast sampled mismatches)
python main.py -c channel -ld 64 -id 128 -ed 5 -lr 1e-3 -b 128 -e 50 -w 4 -d --num-mismatches 2

# Unconditional vanilla IGN baseline (architecture-matched to channel_large)
python main.py -c none -ld 64 -id 128 -lr 1e-3 -b 128 -e 50 -w 4 -d
```
