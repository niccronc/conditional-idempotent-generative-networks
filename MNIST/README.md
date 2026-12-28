# MNIST Training Guide

Before running scripts inside `MNIST/`, install dependencies and the shared `common/` package once from the repository root:
```bash
pip install -r requirements.txt && pip install -e .
```

## YAML-Driven Training (`1 × 28 × 28` Grayscale)
`main.py` takes a minimal CLI referencing a YAML configuration file and/or an existing checkpoint to resume:
- `-c` / `--config`: Path to a YAML training configuration file (see `MNIST/configs/*.yaml`).
- `--resume`: Checkpoint path (e.g. `checkpoints_vanilla_ign/<run_id>/last.ckpt`) to resume in place. Auto-restores all saved `run_config` settings, reuses the checkpoint's directory (preserving `best.ckpt` continuity and appending to TensorBoard `version_0`), rejects conflicting immutable fields (`model`, `loss`, `seed`, `data.noise_std`, `training.out_dir`), and allows overriding mutable fields via `--config` or `-e`.
- `-e` / `--num-epochs`: Optional total-epochs override (especially convenient with `--resume`).

### Reference Configs (`MNIST/configs/`)
- `configs/vanilla_ign.yaml`: Unconditional Vanilla IGN baseline (`ld=64, id=512, lr=1e-4, b=256, e=100`).
- `configs/channel_cign.yaml`: Channel-conditioned CIGN (`ld=64, id=128, ed=5, lr=1e-3, b=128, e=50`).
- `configs/filter_cign.yaml`: Filter-conditioned CIGN (`ld=64, id=128, ed=5, lr=1e-3, b=128, e=50`).

All YAML fields are grouped into `seed`, `monitor` (`metric`, `mode`, `metric_every_n_epochs` — shared by `best.ckpt` and `early_stopping`), `model`, `loss`, `data`, `training`, `callbacks` (`sample_generation_every_n_epochs`), and `early_stopping` (`patience`, `min_delta`; `patience: 0` disables). Reference MNIST configs default to `monitor: {metric: val/loss, mode: min, metric_every_n_epochs: 0}` and `early_stopping: {patience: 5, min_delta: 0.0}` (setting `metric_every_n_epochs > 0` logs `val/fid_{64,192,768}` on 250 fixed-seed samples/class).

### Examples
Run from inside `MNIST/`:
```bash
# Channel-conditioned CIGN
python main.py --config configs/channel_cign.yaml

# Filter-conditioned CIGN
python main.py --config configs/filter_cign.yaml

# Unconditional vanilla IGN baseline
python main.py --config configs/vanilla_ign.yaml

# Resume an existing run in place for more epochs
python main.py --resume checkpoints_vanilla_ign/<run_id>/last.ckpt -e 150
```

### Evaluation (In-Memory FID & Dense Grids)
`evaluate.py` computes `FID_64`, `FID_192`, and `FID_768` directly in memory via `pytorch-fid` (no 20k temporary image files written to disk) and exports publication-ready dense grids (`5×5` for vanilla IGN, `5×10` for CIGN):
```bash
# Evaluate a trained vanilla IGN checkpoint (overall 10k FID + 5x5 grid)
python evaluate.py --ckpt checkpoints_vanilla_ign/<ts>/best.ckpt -c none -ld 64 -id 128 -d --out-dir eval_outputs/vanilla_large

# Evaluate a trained CIGN checkpoint (overall FID + per-class WCFID mean/min/max + 5x10 grid)
python evaluate.py --ckpt checkpoints_with_channel_conditioning/<ts>/best.ckpt -c channel -ld 64 -id 128 -ed 5 -d --out-dir eval_outputs/channel_large
```
