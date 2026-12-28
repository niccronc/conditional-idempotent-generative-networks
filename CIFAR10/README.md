# CIFAR-10 Training Guide

Before running scripts inside `CIFAR10/`, install dependencies and the editable repo packages once from the repository root:
```bash
pip install -r requirements.txt && pip install -e .
```

## Architecture & Defaults (`3 × 32 × 32` RGB, 5-layer DCGAN backbone)
- `-ld` (`--latent-dim`): Base channel width (`int`, default `96` → ~15.6M Vanilla IGN, ~15.7M Channel CIGN, ~2.8M Filter CIGN; pass `-ld 128` for ~26.3M / ~26.4M / ~4.1M).
- `-id` (`--intermediate-dim`): Bottleneck latent dimension (`int`, default `512`).
- `-ed` (`--embedding-dim`): Class embedding dimension (`int`, default `32`).
- `--dropout`: Dropout probability in discriminator and generator (`float`, default `0.15`).
- `-c` (`--conditioning`): `channel`, `filter`, or `none` (unconditional Vanilla IGN baseline; default `channel`).
- `-b` (`--batch-size`): Batch size (`int`, default `128`).
- `-lr` (`--learning-rate`): AdamW learning rate (`float`, default `1e-4`).
- `-e` (`--num-epochs`): Number of epochs (`int`, default `100`).
- `-w` (`--num-workers`): DataLoader worker processes (`int`, default `0`; use `-w 4` on Apple Silicon).
- `-d` (`--download`): Download CIFAR-10 via `torchvision.datasets.CIFAR10`.
- `--noise-std`: Optional Gaussian noise std added to training images in `[-1, 1]` (`float`, default `0.0`). Training images also apply runtime `RandomHorizontalFlip(p=0.5)`.
- `--precision`: Training precision (`auto` selects `16-mixed` on CUDA and `32-true` otherwise).
- `--tightness-loss-ratio-cap`: Optional Shocher et al. (ICLR 2024) per-sample `tanh` tightness loss ratio cap `a` (e.g., `1.5`; default `None` disables capping).
- `--num-mismatches`: Mismatched labels per image (`1..9`; default `None` uses all `9`).
- `--resume`: Checkpoint path (e.g. `checkpoints_vanilla_ign/<run_id>/last.ckpt`) to resume in place. Auto-restores all saved `run_config` settings (architecture, loss weights, seed, workers, callbacks), reuses the checkpoint's directory (preserving `best.ckpt` continuity and appending to TensorBoard `version_0`), rejects conflicting immutable flags, and allows overriding mutable flags (e.g. `-e`, `-lr`, `-b`, `--metric-every-n-epochs`).
- `--sample-generation-every-n-epochs`: Save a fixed-noise RGB grid (`5×10` conditional, `5×5` unconditional) every N epochs (default `5`, `0` disables).
- `--metric-every-n-epochs`: Evaluate and log multi-scale validation metrics (`val/fid_64`, `val/fid_192`, `val/fid_768`, `val/fid_2048` on 250 fixed-seed samples/class = 2,500 total) every N epochs (default `5`, `0` disables). `best.ckpt` continues monitoring `val/loss` by default.

## Example Training Commands (Apple Silicon MPS)
Run from inside `CIFAR10/`:
```bash
# Unconditional Vanilla IGN baseline (recommended ld=96)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py -c none -ld 96 -id 512 -lr 1e-4 -b 128 -e 100 -w 4 -d

# Channel-conditioned CIGN (all 9 mismatches, recommended ld=96)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py -c channel -ld 96 -id 512 -ed 32 -lr 1e-4 -b 128 -e 100 -w 4 -d

# Filter-conditioned CIGN (all 9 mismatches, recommended ld=96)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py -c filter -ld 96 -id 512 -ed 32 -lr 1e-4 -b 128 -e 100 -w 4 -d

# Larger capacity option (switchable purely via CLI with -ld 128)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py -c channel -ld 128 -id 512 -ed 32 -lr 1e-4 -b 128 -e 100 -w 4 -d
```

## Evaluation (In-Memory FID & Dense RGB Grids)
`evaluate.py` computes Overall 10k FID across `FID_64`, `FID_192`, `FID_768`, and `FID_2048` directly in memory via `pytorch-fid` (no temporary image files written to disk) and exports dense `32×32` RGB sample grids (`5×5` for Vanilla IGN, `5×10` with shared per-row noise for CIGN). For conditional checkpoints, `--wcfid-dims` automatically keeps full-rank dimensions strictly below the per-class sample count (`64, 192, 768` at 1,000 samples/class, skipping rank-deficient `2048`).

Run from inside `CIFAR10/`:
```bash
# Vanilla IGN (best validation-loss checkpoint)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_vanilla_ign/<ts>/best.ckpt -c none -ld 96 -id 512 -d --out-dir eval_outputs/vanilla_best

# Vanilla IGN (final-epoch checkpoint)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_vanilla_ign/<ts>/last.ckpt -c none -ld 96 -id 512 -d --out-dir eval_outputs/vanilla_last

# Channel-conditioned CIGN (Overall 10k FID + per-class WCFID + 5x10 RGB grid)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_with_channel_conditioning/<ts>/best.ckpt -c channel -ld 96 -id 512 -ed 32 -d --out-dir eval_outputs/channel_best

# Filter-conditioned CIGN (Overall 10k FID + per-class WCFID + 5x10 RGB grid)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_with_filter_conditioning/<ts>/best.ckpt -c filter -ld 96 -id 512 -ed 32 -d --out-dir eval_outputs/filter_best
```
