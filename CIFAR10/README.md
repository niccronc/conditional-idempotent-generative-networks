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
- `--noise-std`: Optional Gaussian noise std added to training images in `[-1, 1]` (`float`, default `0.0`).
- `--no-hflip`: Disable `RandomHorizontalFlip(p=0.5)` on training images.
- `--clamp-prior`: Clamp sampled Gaussian prior noise to `[-1, 1]` (default is unclamped $\mathcal{N}(0, 1)$).
- `--tight-clamp-ratio`: Optional Shocher et al. (ICLR 2024) per-sample `tanh` tightness clamp ratio `a` (e.g., `1.5`; default `None` disables clamping).
- `--num-mismatches`: Mismatched labels per image (`1..9`; default `None` uses all `9`).
- `--resume`: Checkpoint path (e.g. `last.ckpt`) to resume an interrupted run.
- `--sample-every-n-epochs`: Save a fixed-noise RGB grid (`5×10` conditional, `5×5` unconditional) every N epochs (default `5`, `0` disables).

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
