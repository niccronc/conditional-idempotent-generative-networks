# CIFAR-10 Training Guide

Before running scripts inside `CIFAR10/`, install dependencies and the editable repo packages once from the repository root:
```bash
pip install -r requirements.txt && pip install -e .
```

## YAML-Driven Training (`3 × 32 × 32` RGB, 5-layer DCGAN backbone)
`main.py` takes a minimal CLI referencing a YAML configuration file and/or an existing checkpoint to resume:
- `-c` / `--config`: Path to a YAML training configuration file (see `CIFAR10/configs/*.yaml`).
- `--resume`: Checkpoint path (e.g. `checkpoints_vanilla_ign/<run_id>/last.ckpt`) to resume in place. Auto-restores all saved `run_config` settings, reuses the checkpoint's directory (preserving `best.ckpt` continuity and appending to TensorBoard `version_0`), rejects conflicting immutable fields (`model`, `loss`, `seed`, `data.noise_std`, `training.out_dir`), and allows overriding mutable fields via `--config` or `-e`.
- `-e` / `--num-epochs`: Optional total-epochs override (especially convenient with `--resume`).

### Reference Configs (`CIFAR10/configs/`)
- `configs/vanilla_ign.yaml`: Unconditional Vanilla IGN baseline (`ld=96, id=512, dropout=0.15, tight_noise.ratio_cap=1.5`, ~15.5M params, L1 loss).
- `configs/vanilla_ign_l1_ssim.yaml`: Unconditional Vanilla IGN with `L1 + SSIM` on `loss.rec` only (`criterion=l1_ssim, ssim_weight=0.1, ssim_sigma=0.8` for a 7×7 window on 32×32 RGB) while `loss.idem_noise` and `loss.tight_noise` (`ratio_cap=1.5`) stay pure `l1`, per-epoch `val/fid_2048`, `patience=25`.
- `configs/vanilla_ign_resnet.yaml`: Unconditional ResNet Vanilla IGN (`backbone=resnet, ld=96, id=32` → `4×4×32=512` spatial bottleneck without `Sigmoid`, BatchNorm2d + SiLU + bias-free Conv2d + Upsample+Conv2d, ~16.8M params, pure `l1`, per-epoch `val/fid_2048`, `patience=25`).
- `configs/channel_cign.yaml`: Channel-conditioned CIGN (`ld=96, id=512, ed=32, cond_channels=1`, ~15.7M params).
- `configs/channel_cign_k32.yaml`: Multi-channel Channel-conditioned CIGN (`ld=96, id=512, ed=32, cond_channels=32`, ~18.5M params; controlled ablation expanding per-layer spatial conditioning from 1 to 32 channels).
- `configs/filter_cign.yaml`: Filter-conditioned CIGN (`ld=96, id=512, ed=32`, ~2.9M params).
- `configs/filter_cign_wide.yaml`: Wider Filter-conditioned CIGN (`ld=256, id=512, ed=32`, ~10.94M params; controlled capacity ablation vs. `ld=96`).

All YAML fields are grouped into `seed`, `monitor` (`metric`, `mode`, `metric_every_n_epochs` — shared by `best.ckpt` and `early_stopping`), `model`, `loss`, `data`, `training`, `callbacks` (`sample_generation_every_n_epochs`), and `early_stopping` (`patience`, `min_delta`; `patience: 0` disables). Reference CIFAR-10 CIGN configs monitor `val/fid_2048` every epoch (`mode: min`, `metric_every_n_epochs: 1`, `patience: 25`, `num_mismatches: 3`, evaluated on 250 fixed-seed samples/class = 2,500 total). Training images also apply runtime `RandomHorizontalFlip(p=0.5)`.

## Example Training Commands (Apple Silicon MPS)
Run from inside `CIFAR10/`:
```bash
# Unconditional Vanilla IGN baseline (L1 loss)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/vanilla_ign.yaml

# Unconditional Vanilla IGN with L1 + SSIM loss
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/vanilla_ign_l1_ssim.yaml

# Unconditional Vanilla IGN with ResNet 4x4 spatial bottleneck (pure L1)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/vanilla_ign_resnet.yaml

# Channel-conditioned CIGN (k=1 baseline)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/channel_cign.yaml

# Channel-conditioned CIGN (k=32 conditioning channels per layer)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/channel_cign_k32.yaml

# Filter-conditioned CIGN (ld=96 baseline, ~2.9M params)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/filter_cign.yaml

# Wider Filter-conditioned CIGN (ld=256, ~10.94M params)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --config configs/filter_cign_wide.yaml

# Resume an existing run in place for more epochs (auto-restores all saved config)
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py --resume checkpoints_vanilla_ign/<run_id>/last.ckpt -e 100
```

## Evaluation (In-Memory FID & Dense RGB Grids)
`evaluate.py` computes Overall 10k FID across `FID_64`, `FID_192`, `FID_768`, and `FID_2048` directly in memory via `pytorch-fid` (no temporary image files written to disk) and exports dense `32×32` RGB sample grids (`5×5` for Vanilla IGN, `5×10` with shared per-row noise for CIGN). For conditional checkpoints, `--wcfid-dims` automatically keeps full-rank dimensions strictly below the per-class sample count (`64, 192, 768` at 1,000 samples/class, skipping rank-deficient `2048`).

Run from inside `CIFAR10/`:
```bash
# Vanilla IGN (best checkpoint)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_vanilla_ign/<ts>/best.ckpt -c none -ld 96 -id 512 -d --out-dir eval_outputs/vanilla_best

# Vanilla IGN (ResNet backbone, best checkpoint)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_vanilla_ign/<ts>/best.ckpt -c none --backbone resnet -ld 96 -id 32 -d --out-dir eval_outputs/vanilla_resnet_best

# Vanilla IGN (final-epoch checkpoint)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_vanilla_ign/<ts>/last.ckpt -c none -ld 96 -id 512 -d --out-dir eval_outputs/vanilla_last

# Channel-conditioned CIGN (Overall 10k FID + per-class WCFID + 5x10 RGB grid)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_with_channel_conditioning/<ts>/best.ckpt -c channel -ld 96 -id 512 -ed 32 -d --out-dir eval_outputs/channel_best

# Filter-conditioned CIGN (Overall 10k FID + per-class WCFID + 5x10 RGB grid)
PYTORCH_ENABLE_MPS_FALLBACK=1 python evaluate.py --ckpt checkpoints_with_filter_conditioning/<ts>/best.ckpt -c filter -ld 96 -id 512 -ed 32 -d --out-dir eval_outputs/filter_best
```
