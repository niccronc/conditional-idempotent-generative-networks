"""Unit and Lightning integration tests for YAML configs, in-place resume, and LR override."""

from pathlib import Path
from typing import Dict, List

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from CIFAR10 import main as cifar_main
from MNIST import main as mnist_main
from common.config import (
    TrainConfig,
    default_cifar10_config,
    default_mnist_config,
    load_train_config,
    load_yaml_overrides,
    resolve_training_config,
)
from common.losses import L1SSIMLoss, SSIMLoss
from common.training import (
    RunConfigCallback,
    build_checkpoint_callbacks,
    build_early_stopping_callback,
    resolve_run_dirs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_checked_in_reference_yaml_configs_load_cleanly():
    cifar_configs = sorted((REPO_ROOT / "CIFAR10" / "configs").glob("*.yaml"))
    mnist_configs = sorted((REPO_ROOT / "MNIST" / "configs").glob("*.yaml"))
    assert [p.name for p in cifar_configs] == [
        "channel_cign.yaml",
        "filter_cign.yaml",
        "vanilla_ign.yaml",
        "vanilla_ign_l1_ssim.yaml",
    ]
    assert [p.name for p in mnist_configs] == [
        "channel_cign.yaml",
        "filter_cign.yaml",
        "vanilla_ign.yaml",
    ]

    for cfg_path in cifar_configs:
        cfg = load_train_config(cfg_path, default_cifar10_config())
        assert cfg.tightness_loss_ratio_cap == pytest.approx(1.5)
        assert cfg.latent_dim == 96
        assert cfg.monitor_metric == "val/fid_2048"
        assert cfg.monitor_mode == "min"
        if cfg_path.name == "vanilla_ign.yaml":
            assert cfg.metric_every_n_epochs == 5
            assert cfg.early_stopping_patience == 5
            assert cfg.num_mismatches is None
            assert cfg.criterion == "l1"
        elif cfg_path.name == "vanilla_ign_l1_ssim.yaml":
            assert cfg.conditioning == "none"
            assert cfg.metric_every_n_epochs == 1
            assert cfg.early_stopping_patience == 25
            assert cfg.num_mismatches is None
            assert cfg.criterion == "l1_ssim"
            assert cfg.ssim_weight == pytest.approx(0.5)
            assert cfg.ssim_sigma == pytest.approx(0.8)
        else:
            assert cfg.metric_every_n_epochs == 1
            assert cfg.early_stopping_patience == 25
            assert cfg.num_mismatches == 3
            assert cfg.criterion == "l1"
        assert cfg.early_stopping_min_delta == pytest.approx(0.0)

    for cfg_path in mnist_configs:
        cfg = load_train_config(cfg_path, default_mnist_config())
        assert cfg.data_root == "mnist"
        assert cfg.monitor_metric == "val/loss"
        assert cfg.monitor_mode == "min"
        assert cfg.metric_every_n_epochs == 0
        assert cfg.early_stopping_patience == 5
        assert cfg.early_stopping_min_delta == pytest.approx(0.0)
        assert cfg.criterion == "l1"


def test_yaml_loader_rejects_unknown_sections_keys_and_invalid_values(tmp_path):
    bad_section = _write_yaml(tmp_path / "bad_section.yaml", {"unknown_section": {"a": 1}})
    with pytest.raises(ValueError, match="Unknown top-level key"):
        load_yaml_overrides(bad_section)

    bad_key = _write_yaml(tmp_path / "bad_key.yaml", {"model": {"bogus_param": 42}})
    with pytest.raises(ValueError, match="Unknown key"):
        load_yaml_overrides(bad_key)

    bad_type = _write_yaml(tmp_path / "bad_type.yaml", {"model": 123})
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml_overrides(bad_type)

    bad_val = _write_yaml(tmp_path / "bad_val.yaml", {"model": {"conditioning": "invalid"}})
    with pytest.raises(ValueError, match="conditioning must be one of"):
        load_train_config(bad_val, default_cifar10_config())

    missing_mode = _write_yaml(
        tmp_path / "missing_mode.yaml", {"monitor": {"metric": "val/fid_2048"}}
    )
    with pytest.raises(ValueError, match="specifies 'metric' without 'mode'"):
        load_yaml_overrides(missing_mode)

    bad_mode = _write_yaml(
        tmp_path / "bad_mode.yaml",
        {"monitor": {"metric": "val/fid_2048", "mode": "minimize"}},
    )
    with pytest.raises(ValueError, match="monitor.mode must be one of"):
        load_train_config(bad_mode, default_cifar10_config())

    with pytest.raises(FileNotFoundError):
        load_yaml_overrides(tmp_path / "does_not_exist.yaml")


def test_minimal_cli_parser_accepts_only_config_resume_and_num_epochs():
    for builder in (cifar_main.build_cli_parser, mnist_main.build_cli_parser):
        parser = builder()
        parsed = parser.parse_args(["--config", "foo.yaml", "-e", "50"])
        assert parsed.config == "foo.yaml"
        assert parsed.resume is None
        assert parsed.num_epochs == 50

        # Old sprawling CLI flags must be rejected
        for removed in ("--latent-dim", "--dropout", "--learning-rate", "--lrec-w"):
            with pytest.raises(SystemExit):
                parser.parse_args([removed, "1"])

    # Providing neither --config nor --resume must raise ValueError
    empty_args = cifar_main.build_cli_parser().parse_args([])
    with pytest.raises(ValueError, match="Either --config or --resume"):
        resolve_training_config(empty_args, default_cifar10_config())


def test_resolve_training_config_resume_inherits_saved_validates_immutable_and_overrides_mutable(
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
        "monitor_metric": "val/fid_2048",
        "monitor_mode": "min",
        "learning_rate": 5e-4,
        "batch_size": 64,
        "num_epochs": 50,
        "num_workers": 4,
        "data_root": "/custom/cifar",
        "download": True,
        "precision": "32-true",
        "sample_generation_every_n_epochs": 2,
        "metric_every_n_epochs": 1,
        "early_stopping_patience": 4,
        "early_stopping_min_delta": 0.25,
    }
    torch.save({"run_config": saved_config}, str(ckpt_path))

    parser = cifar_main.build_cli_parser()

    # 1. Passing ONLY --resume and -e 100 inherits ALL immutable AND mutable keys from ckpt
    cli1 = parser.parse_args(["--resume", str(ckpt_path), "-e", "100"])
    resolved1, lr_overridden1 = resolve_training_config(cli1, default_cifar10_config())
    assert lr_overridden1 is False
    assert resolved1.num_epochs == 100
    assert resolved1.conditioning == "none"
    assert resolved1.latent_dim == 64
    assert resolved1.dropout == pytest.approx(0.2)
    assert resolved1.noise_std == pytest.approx(0.05)
    assert resolved1.seed == 7
    assert resolved1.tightness_loss_ratio_cap == pytest.approx(1.5)
    assert resolved1.num_mismatches == 3
    assert resolved1.monitor_metric == "val/fid_2048"
    assert resolved1.monitor_mode == "min"
    assert resolved1.learning_rate == pytest.approx(5e-4)
    assert resolved1.batch_size == 64
    assert resolved1.num_workers == 4
    assert resolved1.data_root == "/custom/cifar"
    assert resolved1.download is True
    assert resolved1.sample_generation_every_n_epochs == 2
    assert resolved1.metric_every_n_epochs == 1
    assert resolved1.early_stopping_patience == 4
    assert resolved1.early_stopping_min_delta == pytest.approx(0.25)
    assert resolved1.out_dir == str(tmp_path.resolve())

    # 2. Passing --resume + YAML with matching immutable fields and mutable overrides (-lr, -b, cadence, early_stopping)
    override_yaml = _write_yaml(
        tmp_path / "override.yaml",
        {
            "monitor": {"metric_every_n_epochs": 5},
            "model": {"conditioning": "none", "latent_dim": 64},
            "loss": {"tightness_loss_ratio_cap": 1.5},
            "data": {"batch_size": 32},
            "training": {"learning_rate": 5e-5, "num_epochs": 120},
            "early_stopping": {"patience": 8, "min_delta": 0.5},
        },
    )
    cli2 = parser.parse_args(["--resume", str(ckpt_path), "--config", str(override_yaml)])
    resolved2, lr_overridden2 = resolve_training_config(cli2, default_cifar10_config())
    assert lr_overridden2 is True
    assert resolved2.learning_rate == pytest.approx(5e-5)
    assert resolved2.batch_size == 32
    assert resolved2.metric_every_n_epochs == 5
    assert resolved2.early_stopping_patience == 8
    assert resolved2.early_stopping_min_delta == pytest.approx(0.5)
    assert resolved2.num_epochs == 120
    # Unmentioned mutable field still inherits from checkpoint
    assert resolved2.num_workers == 4

    # 3. Conflicting immutable fields in YAML must fail fast with ValueError
    for idx, bad_payload in enumerate(
        (
            {"model": {"conditioning": "channel"}},
            {"model": {"latent_dim": 128}},
            {"model": {"dropout": 0.3}},
            {"data": {"noise_std": 0.1}},
            {"seed": 99},
            {"loss": {"lrec_w": 25.0}},
            {"loss": {"tightness_loss_ratio_cap": 2.0}},
            {"loss": {"num_mismatches": 5}},
            {"monitor": {"metric": "val/loss", "mode": "min"}},
            {"monitor": {"metric": "val/fid_2048", "mode": "max"}},
            {"training": {"out_dir": str(tmp_path / "other_dir")}},
        )
    ):
        bad_yaml = _write_yaml(tmp_path / f"bad_{idx}.yaml", bad_payload)
        bad_cli = parser.parse_args(["--resume", str(ckpt_path), "--config", str(bad_yaml)])
        with pytest.raises(ValueError, match="conflicting immutable config field"):
            resolve_training_config(bad_cli, default_cifar10_config())

    # 4. Non-existent checkpoint raises FileNotFoundError
    missing_cli = parser.parse_args(["--resume", str(ckpt_dir / "missing.ckpt")])
    with pytest.raises(FileNotFoundError):
        resolve_training_config(missing_cli, default_cifar10_config())


def test_legacy_checkpoint_without_run_config_requires_yaml_and_resumes_in_place(tmp_path):
    ckpt_dir = tmp_path / "checkpoints_vanilla_ign" / "legacy_run"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "last.ckpt"
    torch.save({"epoch": 10}, str(ckpt_path))

    parser = cifar_main.build_cli_parser()

    # Without --config, legacy checkpoint cannot infer architecture/loss
    cli_no_cfg = parser.parse_args(["--resume", str(ckpt_path), "-e", "20"])
    with pytest.raises(ValueError, match="no saved run_config"):
        resolve_training_config(cli_no_cfg, default_cifar10_config())

    # With --config, emits UserWarning and resumes in place
    cfg_yaml = _write_yaml(
        tmp_path / "legacy.yaml",
        {"model": {"conditioning": "none"}, "training": {"num_epochs": 20}},
    )
    cli_with_cfg = parser.parse_args(["--resume", str(ckpt_path), "--config", str(cfg_yaml)])
    with pytest.warns(UserWarning, match="no saved run_config"):
        resolved, lr_overridden = resolve_training_config(
            cli_with_cfg, default_cifar10_config()
        )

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

    # Phase 1: train epochs 0..2 from YAML; best val/loss=1.0 at epoch 0, last at epoch 2
    cfg1_yaml = _write_yaml(
        tmp_path / "phase1.yaml",
        {
            "model": {"conditioning": "none", "latent_dim": 8, "intermediate_dim": 16},
            "loss": {"tightness_loss_ratio_cap": 1.5},
            "training": {
                "learning_rate": 1e-2,
                "num_epochs": 3,
                "out_dir": str(tmp_path),
            },
        },
    )
    parser = cifar_main.build_cli_parser()
    cfg1, _ = resolve_training_config(
        parser.parse_args(["--config", str(cfg1_yaml)]), default_cifar10_config()
    )
    ckpt_dir, _, _, _ = resolve_run_dirs(cfg1, logging_timestamp=999)
    trainer1 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=cfg1.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir, monitor="val/loss", mode="min"),
            RunConfigCallback(run_config=cfg1.to_run_config()),
        ],
    )
    mod1 = _ScheduledValLossModule(val_losses=val_losses, lr=cfg1.learning_rate)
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
    lr_override_yaml = _write_yaml(
        tmp_path / "lr_override.yaml",
        {"training": {"learning_rate": 2.5e-3, "num_epochs": 5}},
    )
    cfg2, lr_overridden2 = resolve_training_config(
        parser.parse_args(["--resume", str(last_path), "--config", str(lr_override_yaml)]),
        default_cifar10_config(),
    )
    assert lr_overridden2 is True
    ckpt_dir2, _, _, tb_version2 = resolve_run_dirs(cfg2)
    assert ckpt_dir2 == ckpt_dir.resolve()
    assert tb_version2 == 0

    trainer2 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=cfg2.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir2, monitor="val/loss", mode="min"),
            RunConfigCallback(
                run_config=cfg2.to_run_config(),
                override_lr=cfg2.learning_rate if lr_overridden2 else None,
            ),
        ],
    )
    mod2 = _ScheduledValLossModule(val_losses=val_losses, lr=cfg2.learning_rate)
    trainer2.fit(mod2, loader, loader, ckpt_path=str(last_path))

    # best.ckpt MUST stay at epoch 0 (NOT overwritten by resumed epoch 3!), last.ckpt at epoch 4
    best2 = torch.load(str(best_path), map_location="cpu", weights_only=False)
    last2 = torch.load(str(last_path), map_location="cpu", weights_only=False)
    assert best2["epoch"] == 0
    assert last2["epoch"] == 4
    assert last2["run_config"]["learning_rate"] == pytest.approx(2.5e-3)
    assert mod2.observed_lrs and all(lr == pytest.approx(2.5e-3) for lr in mod2.observed_lrs)

    # Phase 3: resume again with ONLY --resume and -e 6 (no YAML); val/loss=0.25 beats 1.0
    cfg3, lr_overridden3 = resolve_training_config(
        parser.parse_args(["--resume", str(last_path), "-e", "6"]),
        default_cifar10_config(),
    )
    assert lr_overridden3 is False
    assert cfg3.learning_rate == pytest.approx(2.5e-3)

    trainer3 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=cfg3.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir2, monitor="val/loss", mode="min"),
            RunConfigCallback(run_config=cfg3.to_run_config()),
        ],
    )
    mod3 = _ScheduledValLossModule(val_losses=val_losses, lr=cfg3.learning_rate)
    trainer3.fit(mod3, loader, loader, ckpt_path=str(last_path))

    best3 = torch.load(str(best_path), map_location="cpu", weights_only=False)
    last3 = torch.load(str(last_path), map_location="cpu", weights_only=False)
    assert best3["epoch"] == 5
    assert last3["epoch"] == 5


def test_early_stopping_resume_preserves_overridden_patience(tmp_path):
    loader = DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=4)
    # Best val/loss=1.0 at epoch 0, strictly worsening thereafter
    val_losses = {e: 1.0 + float(e) for e in range(10)}

    # Phase 1: patience=2 -> stops at epoch 2 (wait_count=2, best_score=1.0)
    cfg1_yaml = _write_yaml(
        tmp_path / "es_phase1.yaml",
        {
            "monitor": {"metric": "val/loss", "mode": "min", "metric_every_n_epochs": 0},
            "model": {"conditioning": "none", "latent_dim": 8, "intermediate_dim": 16},
            "training": {"num_epochs": 10, "out_dir": str(tmp_path)},
            "early_stopping": {"patience": 2, "min_delta": 0.0},
        },
    )
    parser = cifar_main.build_cli_parser()
    cfg1, _ = resolve_training_config(
        parser.parse_args(["--config", str(cfg1_yaml)]), default_cifar10_config()
    )
    ckpt_dir, _, _, _ = resolve_run_dirs(cfg1, logging_timestamp=777)
    es1 = build_early_stopping_callback(
        monitor=cfg1.monitor_metric,
        mode=cfg1.monitor_mode,
        patience=cfg1.early_stopping_patience,
        min_delta=cfg1.early_stopping_min_delta,
    )
    trainer1 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=cfg1.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir, monitor="val/loss", mode="min"),
            RunConfigCallback(run_config=cfg1.to_run_config()),
            es1,
        ],
    )
    trainer1.fit(_ScheduledValLossModule(val_losses=val_losses), loader, loader)
    assert es1.stopped_epoch == 2

    # Phase 2: resume with higher patience=4 -> must NOT be clobbered back to 2 by load_state_dict;
    # wait_count resumes at 2, so epochs 3 (wait=3) and 4 (wait=4) run before stopping at epoch 4.
    last_path = ckpt_dir / "last.ckpt"
    override_yaml = _write_yaml(
        tmp_path / "es_phase2.yaml",
        {"early_stopping": {"patience": 4}},
    )
    cfg2, _ = resolve_training_config(
        parser.parse_args(["--resume", str(last_path), "--config", str(override_yaml)]),
        default_cifar10_config(),
    )
    assert cfg2.early_stopping_patience == 4

    es2 = build_early_stopping_callback(
        monitor=cfg2.monitor_metric,
        mode=cfg2.monitor_mode,
        patience=cfg2.early_stopping_patience,
        min_delta=cfg2.early_stopping_min_delta,
    )
    trainer2 = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=cfg2.num_epochs,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            *build_checkpoint_callbacks(ckpt_dir=ckpt_dir, monitor="val/loss", mode="min"),
            RunConfigCallback(run_config=cfg2.to_run_config()),
            es2,
        ],
    )
    trainer2.fit(
        _ScheduledValLossModule(val_losses=val_losses),
        loader,
        loader,
        ckpt_path=str(last_path),
    )

    assert es2.patience == 4
    assert es2.stopped_epoch == 4
    best_ckpt = torch.load(str(ckpt_dir / "best.ckpt"), map_location="cpu", weights_only=False)
    last_ckpt = torch.load(str(last_path), map_location="cpu", weights_only=False)
    assert best_ckpt["epoch"] == 0
    assert last_ckpt["epoch"] == 4


def test_yaml_criterion_config_validation_resume_immutability_and_trainer_wiring(tmp_path):
    # Invalid criterion / ssim_weight / ssim_sigma values rejected
    for bad_loss in (
        {"criterion": "mse"},
        {"criterion": "l1_ssim", "ssim_weight": 1.5},
        {"criterion": "l1_ssim", "ssim_weight": -0.1},
        {"criterion": "ssim", "ssim_sigma": 0.0},
    ):
        bad_yaml = _write_yaml(tmp_path / f"bad_{abs(hash(str(bad_loss)))}.yaml", {"loss": bad_loss})
        with pytest.raises(ValueError):
            load_train_config(bad_yaml, default_cifar10_config())

    # Resume inherits criterion fields and rejects immutable conflicts
    ckpt_dir = tmp_path / "checkpoints_vanilla_ign" / "ssim_run"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "last.ckpt"
    saved_cfg = TrainConfig(
        conditioning="none",
        criterion="l1_ssim",
        ssim_weight=0.5,
        ssim_sigma=0.8,
        tightness_loss_ratio_cap=1.5,
    )
    torch.save({"run_config": saved_cfg.to_run_config()}, str(ckpt_path))

    parser = cifar_main.build_cli_parser()
    resolved, _ = resolve_training_config(
        parser.parse_args(["--resume", str(ckpt_path), "-e", "120"]),
        default_cifar10_config(),
    )
    assert resolved.criterion == "l1_ssim"
    assert resolved.ssim_weight == pytest.approx(0.5)
    assert resolved.ssim_sigma == pytest.approx(0.8)

    for idx, conflicting in enumerate(
        (
            {"loss": {"criterion": "l1"}},
            {"loss": {"ssim_weight": 0.84}},
            {"loss": {"ssim_sigma": 1.5}},
        )
    ):
        conflict_yaml = _write_yaml(tmp_path / f"conflict_{idx}.yaml", conflicting)
        with pytest.raises(ValueError, match="conflicting immutable config field"):
            resolve_training_config(
                parser.parse_args(["--resume", str(ckpt_path), "--config", str(conflict_yaml)]),
                default_cifar10_config(),
            )

    # Legacy checkpoint without criterion keys still resumes cleanly with default l1
    legacy_ckpt_path = ckpt_dir / "legacy.ckpt"
    legacy_run_cfg = saved_cfg.to_run_config()
    for k in ("criterion", "ssim_weight", "ssim_sigma"):
        legacy_run_cfg.pop(k, None)
    torch.save({"run_config": legacy_run_cfg}, str(legacy_ckpt_path))
    legacy_resolved, _ = resolve_training_config(
        parser.parse_args(["--resume", str(legacy_ckpt_path)]),
        default_cifar10_config(),
    )
    assert legacy_resolved.criterion == "l1"

    # Both CIFAR-10 and MNIST initialize_model wire the configured criterion
    cifar_v = cifar_main.initialize_model(
        TrainConfig(
            conditioning="none",
            latent_dim=8,
            intermediate_dim=16,
            criterion="l1_ssim",
            ssim_weight=0.5,
            ssim_sigma=0.8,
        )
    )
    assert isinstance(cifar_v.criterion, L1SSIMLoss)
    assert cifar_v.criterion.ssim_weight == pytest.approx(0.5)
    assert cifar_v.criterion.sigma == pytest.approx(0.8)

    cifar_c = cifar_main.initialize_model(
        TrainConfig(
            conditioning="channel",
            latent_dim=8,
            intermediate_dim=16,
            embedding_dim=4,
            criterion="ssim",
            ssim_sigma=1.0,
        )
    )
    assert isinstance(cifar_c.criterion, SSIMLoss)
    assert cifar_c.criterion.sigma == pytest.approx(1.0)

    mnist_v = mnist_main.initialize_model(
        TrainConfig(
            conditioning="none",
            latent_dim=8,
            intermediate_dim=16,
            criterion="l1_ssim",
            ssim_weight=0.25,
            ssim_sigma=0.8,
        )
    )
    assert isinstance(mnist_v.criterion, L1SSIMLoss)
    assert mnist_v.criterion.ssim_weight == pytest.approx(0.25)

    mnist_c = mnist_main.initialize_model(
        TrainConfig(
            conditioning="channel",
            latent_dim=8,
            intermediate_dim=16,
            embedding_dim=4,
            criterion="l1",
        )
    )
    assert isinstance(mnist_c.criterion, nn.L1Loss)
