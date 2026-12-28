"""Unit and Lightning integration tests for resumable run_config, in-place resume, and LR override."""

from typing import Dict, List

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from CIFAR10 import main as cifar_main
from MNIST import main as mnist_main
from common.training import (
    RunConfigCallback,
    build_checkpoint_callbacks,
    extract_run_config,
    parse_args_with_explicit,
    resolve_resume_args,
    resolve_run_dirs,
)


class _ScheduledValLossModule(pl.LightningModule):
    """Tiny LightningModule with deterministic per-epoch val/loss and LR recording."""

    def __init__(self, val_losses: Dict[int, float], lr: float = 1e-2):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.val_losses = val_losses
        self.lr = lr
        self.observed_lrs: List[float] = []

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        self.observed_lrs.append(float(opt.param_groups[0]["lr"]))
        return (self.w - 5.0).pow(2).mean()

    def validation_step(self, batch, batch_idx):
        self.log("val/loss", float(self.val_losses[self.current_epoch]))

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr)


def test_parse_args_with_explicit_tracks_only_passed_flags_and_restores_defaults():
    for builder in (cifar_main.build_argument_parser, mnist_main.build_argument_parser):
        parser = builder()
        args, explicit = parse_args_with_explicit(
            parser, ["-c", "none", "-e", "100", "-d", "--metric-every-n-epochs", "1"]
        )
        assert explicit == {"conditioning", "num_epochs", "download", "metric_every_n_epochs"}
        assert args.conditioning == "none"
        assert args.num_epochs == 100
        assert args.download is True
        assert args.metric_every_n_epochs == 1

        # Defaults on parser must remain intact after parse_args_with_explicit
        fresh = parser.parse_args([])
        assert fresh.conditioning == "channel"
        assert fresh.num_epochs == 100
        assert fresh.download is False


def test_resolve_resume_args_inherits_saved_config_validates_immutable_and_overrides_mutable(
    tmp_path,
):
    ckpt_dir = tmp_path / "checkpoints_vanilla_ign" / "my_custom_run"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "last.ckpt"

    saved_config = {
        "conditioning": "none",
        "latent_dim": 64,
        "intermediate_dim": 256,
        "embedding_dim": 16,
        "dropout": 0.2,
        "noise_std": 0.05,
        "seed": 7,
        "lrec_w": 15.0,
        "lidem_noise_w": 18.0,
        "ltight_noise_w": 2.0,
        "lidem_mismatch_w": 4.0,
        "ltight_mismatch_w": 1.5,
        "tightness_loss_ratio_cap": 1.5,
        "num_mismatches": 3,
        "learning_rate": 5e-4,
        "batch_size": 64,
        "num_epochs": 50,
        "num_workers": 4,
        "data_root": "/custom/cifar",
        "download": True,
        "precision": "32-true",
        "sample_generation_every_n_epochs": 2,
        "metric_every_n_epochs": 1,
    }
    torch.save({"run_config": saved_config}, str(ckpt_path))

    # 1. Passing ONLY --resume and -e 100 inherits ALL other immutable AND mutable keys
    parser = cifar_main.build_argument_parser()
    args, explicit = parse_args_with_explicit(
        parser, ["--resume", str(ckpt_path), "-e", "100"]
    )
    resolved, lr_overridden = resolve_resume_args(args, explicit)
    assert lr_overridden is False
    assert resolved.num_epochs == 100
    assert resolved.conditioning == "none"
    assert resolved.latent_dim == 64
    assert resolved.dropout == pytest.approx(0.2)
    assert resolved.noise_std == pytest.approx(0.05)
    assert resolved.seed == 7
    assert resolved.tightness_loss_ratio_cap == pytest.approx(1.5)
    assert resolved.num_mismatches == 3
    assert resolved.learning_rate == pytest.approx(5e-4)
    assert resolved.batch_size == 64
    assert resolved.num_workers == 4
    assert resolved.data_root == "/custom/cifar"
    assert resolved.download is True
    assert resolved.sample_generation_every_n_epochs == 2
    assert resolved.metric_every_n_epochs == 1
    assert resolved.out_dir == str(tmp_path.resolve())

    # 2. Explicitly passing matching immutable flags + overriding mutable flags (-lr, -b, cadence)
    args2, explicit2 = parse_args_with_explicit(
        parser,
        [
            "--resume",
            str(ckpt_path),
            "-c",
            "none",
            "-ld",
            "64",
            "--tightness-loss-ratio-cap",
            "1.5",
            "-lr",
            "5e-5",
            "-b",
            "32",
            "--metric-every-n-epochs",
            "5",
            "-e",
            "120",
        ],
    )
    resolved2, lr_overridden2 = resolve_resume_args(args2, explicit2)
    assert lr_overridden2 is True
    assert resolved2.learning_rate == pytest.approx(5e-5)
    assert resolved2.batch_size == 32
    assert resolved2.metric_every_n_epochs == 5
    assert resolved2.num_epochs == 120

    # 3. Conflicting immutable flags must fail fast with ValueError
    for bad_flag in (
        ["-c", "channel"],
        ["-ld", "128"],
        ["--dropout", "0.3"],
        ["--noise-std", "0.1"],
        ["-s", "99"],
        ["--lrec-w", "25.0"],
        ["--tightness-loss-ratio-cap", "2.0"],
        ["--num-mismatches", "5"],
        ["--out-dir", str(tmp_path / "other_dir")],
    ):
        bad_args, bad_explicit = parse_args_with_explicit(
            parser, ["--resume", str(ckpt_path), *bad_flag]
        )
        with pytest.raises(ValueError, match="conflicting immutable argument"):
            resolve_resume_args(bad_args, bad_explicit)

    # 4. Non-existent checkpoint raises FileNotFoundError
    missing_args, missing_explicit = parse_args_with_explicit(
        parser, ["--resume", str(ckpt_dir / "missing.ckpt")]
    )
    with pytest.raises(FileNotFoundError):
        resolve_resume_args(missing_args, missing_explicit)


def test_legacy_checkpoint_without_run_config_warns_and_reuses_parent_dir(tmp_path):
    ckpt_dir = tmp_path / "checkpoints_vanilla_ign" / "legacy_run"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "last.ckpt"
    torch.save({"epoch": 10}, str(ckpt_path))

    parser = cifar_main.build_argument_parser()
    args, explicit = parse_args_with_explicit(
        parser, ["--resume", str(ckpt_path), "-c", "none", "-e", "20"]
    )
    with pytest.warns(UserWarning, match="no saved run_config"):
        resolved, lr_overridden = resolve_resume_args(args, explicit)

    assert lr_overridden is False
    assert resolved.conditioning == "none"
    assert resolved.num_epochs == 20
    assert resolved.out_dir == str(tmp_path.resolve())

    res_ckpt_dir, res_log_dir, res_run_name, tb_version = resolve_run_dirs(resolved)
    assert res_ckpt_dir == ckpt_dir.resolve()
    assert res_log_dir == tmp_path.resolve() / "vanilla_ign" / "legacy_run"
    assert res_run_name == "IGN_vanilla_legacy_run"
    assert tb_version == 0


def test_in_place_resume_preserves_best_ckpt_and_applies_lr_override(tmp_path):
    loader = DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=4)
    val_losses = {0: 1.0, 1: 5.0, 2: 9.0, 3: 13.0, 4: 17.0, 5: 0.25}

    # Phase 1: train epochs 0..2; best val/loss=1.0 at epoch 0, last at epoch 2
    parser = cifar_main.build_argument_parser()
    args1, _ = parse_args_with_explicit(
        parser,
        [
            "-c",
            "none",
            "-ld",
            "8",
            "-id",
            "16",
            "-lr",
            "1e-2",
            "-e",
            "3",
            "--out-dir",
            str(tmp_path),
            "--tightness-loss-ratio-cap",
            "1.5",
        ],
    )
    ckpt_dir, _, _, _ = resolve_run_dirs(args1, logging_timestamp=999)
    trainer1 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir, monitor="val/loss", mode="min"),
            RunConfigCallback(run_config=extract_run_config(args1)),
        ],
    )
    mod1 = _ScheduledValLossModule(val_losses=val_losses, lr=1e-2)
    trainer1.fit(mod1, loader, loader)

    best_path = ckpt_dir / "best.ckpt"
    last_path = ckpt_dir / "last.ckpt"
    best1 = torch.load(str(best_path), map_location="cpu", weights_only=False)
    last1 = torch.load(str(last_path), map_location="cpu", weights_only=False)
    assert best1["epoch"] == 0
    assert last1["epoch"] == 2
    assert last1["run_config"]["tightness_loss_ratio_cap"] == pytest.approx(1.5)
    assert last1["run_config"]["learning_rate"] == pytest.approx(1e-2)

    # Phase 2: resume in-place for epochs 3..4 with worse val/loss (13.0, 17.0) and new LR=2.5e-3
    args2, explicit2 = parse_args_with_explicit(
        parser, ["--resume", str(last_path), "-e", "5", "-lr", "2.5e-3"]
    )
    args2, lr_overridden2 = resolve_resume_args(args2, explicit2)
    assert lr_overridden2 is True
    ckpt_dir2, _, _, tb_version2 = resolve_run_dirs(args2)
    assert ckpt_dir2 == ckpt_dir.resolve()
    assert tb_version2 == 0

    trainer2 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=args2.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir2, monitor="val/loss", mode="min"),
            RunConfigCallback(
                run_config=extract_run_config(args2),
                override_lr=args2.learning_rate if lr_overridden2 else None,
            ),
        ],
    )
    mod2 = _ScheduledValLossModule(val_losses=val_losses, lr=args2.learning_rate)
    trainer2.fit(mod2, loader, loader, ckpt_path=str(last_path))

    # best.ckpt MUST stay at epoch 0 (NOT overwritten by resumed epoch 3!), last.ckpt at epoch 4
    best2 = torch.load(str(best_path), map_location="cpu", weights_only=False)
    last2 = torch.load(str(last_path), map_location="cpu", weights_only=False)
    assert best2["epoch"] == 0
    assert last2["epoch"] == 4
    assert last2["run_config"]["learning_rate"] == pytest.approx(2.5e-3)
    # Restored AdamW optimizer actually used the overridden learning rate 2.5e-3
    assert mod2.observed_lrs and all(lr == pytest.approx(2.5e-3) for lr in mod2.observed_lrs)

    # Phase 3: resume again to epoch 5 where val/loss=0.25 beats 1.0 -> best.ckpt MUST update
    args3, explicit3 = parse_args_with_explicit(
        parser, ["--resume", str(last_path), "-e", "6"]
    )
    args3, lr_overridden3 = resolve_resume_args(args3, explicit3)
    assert lr_overridden3 is False
    assert args3.learning_rate == pytest.approx(2.5e-3)

    trainer3 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=args3.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir2, monitor="val/loss", mode="min"),
            RunConfigCallback(run_config=extract_run_config(args3)),
        ],
    )
    mod3 = _ScheduledValLossModule(val_losses=val_losses, lr=args3.learning_rate)
    trainer3.fit(mod3, loader, loader, ckpt_path=str(last_path))

    best3 = torch.load(str(best_path), map_location="cpu", weights_only=False)
    last3 = torch.load(str(last_path), map_location="cpu", weights_only=False)
    assert best3["epoch"] == 5
    assert last3["epoch"] == 5
