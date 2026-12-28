"""Offline unit and Lightning integration tests for MetricCallback and MultiScaleFIDMetric."""

from typing import List, Tuple

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.metrics import MultiScaleFIDMetric
from common.training import (
    EarlyStopping,
    MetricCallback,
    build_checkpoint_callbacks,
    build_early_stopping_callback,
)


class _MockMultiScaleExtractor(nn.Module):
    """Lightweight offline substitute for InceptionV3 returning 4D spatial feature maps."""

    def __init__(self, dims=(4, 8, 12)):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(3, dim, kernel_size=3, padding=1) for dim in dims]
        )

    def forward(self, x: torch.Tensor):
        return [conv(x) for conv in self.convs]


class _CountingIterable:
    """Iterable wrapper that counts how many full iterations occur."""

    def __init__(self, batches):
        self.batches = list(batches)
        self.iter_count = 0

    def __iter__(self):
        self.iter_count += 1
        return iter(self.batches)


class _RecordingUnconditionalModule(pl.LightningModule):
    def __init__(self, channels: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.seen_z: List[torch.Tensor] = []

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self.seen_z.append(z.detach().cpu().clone())
        return torch.tanh(self.conv(z))

    def training_step(self, batch, batch_idx):
        x, _ = batch
        loss = (self.conv(x) - x).pow(2).mean()
        self.log("train/loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        self.log("val/loss", 1.0 + float(self.current_epoch))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)


class _RecordingConditionalModule(pl.LightningModule):
    def __init__(self, num_classes: int = 4, channels: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.embed = nn.Embedding(num_classes, channels)
        self.seen_inputs: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def forward(self, z: torch.Tensor, y: torch.Tensor):
        self.seen_inputs.append((z.detach().cpu().clone(), y.detach().cpu().clone()))
        bias = self.embed(y).view(-1, z.shape[1], 1, 1)
        return torch.tanh(self.conv(z) + bias), y

    def training_step(self, batch, batch_idx):
        x, y = batch
        pred, _ = self(x, y)
        return (pred - x).pow(2).mean()

    def validation_step(self, batch, batch_idx):
        self.log("val/loss", 1.0 + float(self.current_epoch))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)


def test_metric_callback_validates_every_n_epochs():
    with pytest.raises(ValueError, match="every_n_epochs must be >= 0"):
        MetricCallback(metric_fn=lambda trainer, module: {}, every_n_epochs=-1)


def test_metric_callback_cadence_and_logging_with_lightning_trainer():
    pl.seed_everything(0)
    images = torch.rand(8, 3, 8, 8) * 2.0 - 1.0
    labels = torch.arange(8) % 4
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    evaluated_epochs: List[int] = []
    was_training_inside_fn: List[bool] = []

    def custom_metric(trainer, pl_module):
        evaluated_epochs.append(trainer.current_epoch + 1)
        was_training_inside_fn.append(pl_module.training)
        return {
            "val/custom_a": float(trainer.current_epoch + 1),
            "val/custom_b": 2.5,
        }

    module = _RecordingUnconditionalModule(channels=3)
    cb = MetricCallback(metric_fn=custom_metric, every_n_epochs=2)
    disabled_cb = MetricCallback(
        metric_fn=lambda trainer, pl_module: {"val/never": 1.0}, every_n_epochs=0
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=5,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[cb, disabled_cb],
    )
    trainer.fit(module, loader, loader)

    assert evaluated_epochs == [2, 4]
    assert was_training_inside_fn == [False, False]
    assert "val/custom_a" in trainer.callback_metrics
    assert "val/custom_b" in trainer.callback_metrics
    assert float(trainer.callback_metrics["val/custom_a"]) == pytest.approx(4.0)
    assert float(trainer.callback_metrics["val/custom_b"]) == pytest.approx(2.5)
    assert "val/never" not in trainer.callback_metrics


def test_multiscale_fid_metric_validates_arguments():
    with pytest.raises(ValueError, match="dims"):
        MultiScaleFIDMetric(dims=())
    with pytest.raises(ValueError, match="batch_size"):
        MultiScaleFIDMetric(batch_size=0)
    with pytest.raises(ValueError, match="samples_per_class"):
        MultiScaleFIDMetric(samples_per_class=0)
    with pytest.raises(ValueError, match="num_samples"):
        MultiScaleFIDMetric(conditional=False, num_samples=0)
    with pytest.raises(ValueError, match="num_classes"):
        MultiScaleFIDMetric(conditional=True, num_classes=0)
    with pytest.raises(ValueError, match="max_real_samples"):
        MultiScaleFIDMetric(max_real_samples=0)

    metric = MultiScaleFIDMetric(
        dims=(4, 8),
        samples_per_class=4,
        num_classes=2,
        feature_extractor=_MockMultiScaleExtractor(dims=(4, 8)),
    )
    with pytest.raises(ValueError, match="No real validation dataloader"):
        metric.compute(_RecordingUnconditionalModule())


def test_multiscale_fid_metric_unconditional_caches_real_and_reuses_exact_same_noise():
    torch.manual_seed(0)
    dims = (4, 8, 12)
    real_batches = [
        (torch.rand(12, 3, 8, 8) * 2.0 - 1.0, torch.zeros(12, dtype=torch.long)),
        (torch.rand(12, 3, 8, 8) * 2.0 - 1.0, torch.zeros(12, dtype=torch.long)),
    ]
    counting_loader = _CountingIterable(real_batches)

    module = _RecordingUnconditionalModule(channels=3)
    module.train()
    metric = MultiScaleFIDMetric(
        dims=dims,
        num_samples=20,
        batch_size=8,
        conditional=False,
        image_shape=(3, 8, 8),
        seed=42,
        metric_prefix="val/fid",
        real_dataloader=counting_loader,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )

    scores_1 = metric.compute(module)
    z_call_1 = torch.cat(module.seen_z, dim=0)
    module.seen_z.clear()
    assert module.training is True
    assert counting_loader.iter_count == 1
    assert set(scores_1.keys()) == {"val/fid_4", "val/fid_8", "val/fid_12"}
    assert all(v >= 0.0 and torch.isfinite(torch.tensor(v)) for v in scores_1.values())

    # Second call reuses cached real stats AND feeds the exact same noise vectors
    scores_2 = metric.compute(module)
    z_call_2 = torch.cat(module.seen_z, dim=0)
    assert counting_loader.iter_count == 1
    assert z_call_1.shape == (20, 3, 8, 8)
    assert torch.equal(z_call_1, z_call_2)
    assert scores_1 == scores_2

    # Preserves eval mode when module starts in eval mode
    module.eval()
    metric.reset_cache()
    _ = metric.compute(module)
    assert module.training is False
    assert counting_loader.iter_count == 2


def test_multiscale_fid_metric_conditional_balanced_classes_and_fixed_samples():
    torch.manual_seed(1)
    dims = (4, 8)
    num_classes = 4
    samples_per_class = 5
    # Raw tensor (unlabeled) real batches + max_real_samples cap
    raw_real_loader = [
        torch.rand(12, 3, 8, 8) * 2.0 - 1.0,
        torch.rand(12, 3, 8, 8) * 2.0 - 1.0,
    ]

    module = _RecordingConditionalModule(num_classes=num_classes, channels=3)
    metric = MultiScaleFIDMetric(
        dims=dims,
        samples_per_class=samples_per_class,
        batch_size=6,
        conditional=True,
        num_classes=num_classes,
        image_shape=(3, 8, 8),
        seed=7,
        real_dataloader=raw_real_loader,
        max_real_samples=18,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )

    scores_1 = metric.compute(module)
    z_1 = torch.cat([z for z, _ in module.seen_inputs], dim=0)
    y_1 = torch.cat([y for _, y in module.seen_inputs], dim=0)
    module.seen_inputs.clear()

    scores_2 = metric.compute(module)
    z_2 = torch.cat([z for z, _ in module.seen_inputs], dim=0)
    y_2 = torch.cat([y for _, y in module.seen_inputs], dim=0)

    assert z_1.shape == (num_classes * samples_per_class, 3, 8, 8)
    assert torch.equal(z_1, z_2)
    assert torch.equal(y_1, y_2)
    for c in range(num_classes):
        assert int((y_1 == c).sum()) == samples_per_class
    assert scores_1 == scores_2


def test_multiscale_fid_metric_with_metric_callback_and_trainer_val_dataloaders(tmp_path):
    pl.seed_everything(0)
    dims = (4, 8)
    num_classes = 4
    images = torch.rand(16, 3, 8, 8) * 2.0 - 1.0
    labels = torch.arange(16) % num_classes
    loader = DataLoader(TensorDataset(images, labels), batch_size=8)

    module = _RecordingConditionalModule(num_classes=num_classes, channels=3)
    fid_metric = MultiScaleFIDMetric(
        dims=dims,
        samples_per_class=4,
        batch_size=8,
        conditional=True,
        num_classes=num_classes,
        image_shape=(3, 8, 8),
        seed=42,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )
    fid_cb = MetricCallback(metric_fn=fid_metric, every_n_epochs=2)
    ckpt_cbs = build_checkpoint_callbacks(ckpt_dir=tmp_path, monitor="val/loss", mode="min")

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=4,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[*ckpt_cbs, fid_cb],
    )
    trainer.fit(module, loader, loader)

    assert "val/loss" in trainer.callback_metrics
    assert "val/fid_4" in trainer.callback_metrics
    assert "val/fid_8" in trainer.callback_metrics
    assert torch.isfinite(trainer.callback_metrics["val/fid_4"])
    assert torch.isfinite(trainer.callback_metrics["val/fid_8"])

    # best.ckpt monitors val/loss (lowest at epoch 0), last.ckpt updates to final epoch 3
    best_ckpt = torch.load(tmp_path / "best.ckpt", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    assert best_ckpt["epoch"] == 0
    assert last_ckpt["epoch"] == 3


def test_build_early_stopping_callback_validation_and_disable():
    # Requires explicit monitor and mode
    with pytest.raises(TypeError):
        build_early_stopping_callback("val/loss")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="monitor"):
        build_early_stopping_callback("", "min")
    with pytest.raises(ValueError, match="mode"):
        build_early_stopping_callback("val/loss", "invalid")
    with pytest.raises(ValueError, match="patience"):
        build_early_stopping_callback("val/loss", "min", patience=-1)
    with pytest.raises(ValueError, match="min_delta"):
        build_early_stopping_callback("val/loss", "min", min_delta=-0.1)

    assert build_early_stopping_callback("val/loss", "min", patience=0) is None

    cb = build_early_stopping_callback(
        monitor="val/fid_2048", mode="min", patience=5, min_delta=0.25
    )
    assert isinstance(cb, EarlyStopping)
    assert cb.monitor == "val/fid_2048"
    assert cb.mode == "min"
    assert cb.patience == 5
    assert cb.min_delta == pytest.approx(-0.25)


def test_early_stopping_and_best_ckpt_align_with_periodic_metric_callback(tmp_path):
    pl.seed_everything(0)
    images = torch.rand(8, 3, 8, 8) * 2.0 - 1.0
    labels = torch.arange(8) % 4
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    # Periodic metric fires every 2 epochs (epochs 2, 4, 6, 8 -> 0-indexed 1, 3, 5, 7):
    #   ep 1: 10.0 (best=10.0, wait=0)
    #   ep 3:  5.0 (best=5.0,  wait=0)
    #   ep 5:  4.8 (only 0.2 better < min_delta=0.5 -> wait=1; not a real early-stop improvement)
    #   ep 7:  6.0 (worse -> wait=2 == patience -> STOP right after ep 7!)
    # Meanwhile val/loss improves every single epoch (opposite signal) to confirm
    # best.ckpt and EarlyStopping truly follow val/custom_fid, not val/loss.
    scheduled_fid = {1: 10.0, 3: 5.0, 5: 4.8, 7: 6.0, 9: 7.0, 11: 8.0}
    evaluated_epochs: List[int] = []

    class _DecreasingLossModule(_RecordingUnconditionalModule):
        def validation_step(self, batch, batch_idx):
            self.log("val/loss", 100.0 - float(self.current_epoch))

    def fid_fn(trainer, pl_module):
        evaluated_epochs.append(trainer.current_epoch)
        return {"val/custom_fid": scheduled_fid[trainer.current_epoch]}

    metric_cb = MetricCallback(metric_fn=fid_fn, every_n_epochs=2)
    ckpt_cbs = build_checkpoint_callbacks(
        ckpt_dir=tmp_path, monitor="val/custom_fid", mode="min"
    )
    es_cb = build_early_stopping_callback(
        monitor="val/custom_fid", mode="min", patience=2, min_delta=0.5
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=14,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[*ckpt_cbs, metric_cb, es_cb],
    )
    trainer.fit(_DecreasingLossModule(channels=3), loader, loader)

    # Stopped immediately after 4th evaluation (0-indexed epoch 7), well before max_epochs=14
    assert evaluated_epochs == [1, 3, 5, 7]
    assert es_cb.stopped_epoch == 7
    assert trainer.current_epoch == 8

    best_ckpt = torch.load(tmp_path / "best.ckpt", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    # best.ckpt tracked val/custom_fid minimum (ep 5 = 4.8), NOT val/loss minimum (ep 7)
    assert best_ckpt["epoch"] == 5
    # last.ckpt saved the actual stopped epoch (ep 7)
    assert last_ckpt["epoch"] == 7


def test_misspelled_monitor_metric_raises_after_first_metric_callback_run(tmp_path):
    pl.seed_everything(0)
    images = torch.rand(4, 3, 8, 8) * 2.0 - 1.0
    labels = torch.zeros(4, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    metric_cb = MetricCallback(
        metric_fn=lambda trainer, module: {"val/fid_64": 1.0}, every_n_epochs=2
    )
    es_cb = build_early_stopping_callback(
        monitor="val/typo_metric", mode="min", patience=2
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[metric_cb, es_cb],
    )
    with pytest.raises(RuntimeError, match="val/typo_metric"):
        trainer.fit(_RecordingUnconditionalModule(channels=3), loader, loader)
