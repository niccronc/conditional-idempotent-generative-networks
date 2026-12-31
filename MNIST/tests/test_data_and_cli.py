"""Tests for picklable MNIST transforms, dense grid visualization, and main.py CLI."""

import pickle

from PIL import Image
import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from MNIST import main as train_main
from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.CIGN_filter.model_with_filter_conditioning import CIGNWithFilterConditioning
from MNIST.data import build_mnist_transforms
from common.config import default_mnist_config, load_train_config
from common.lightning_modules import IdempotentNetworkWithConditioning
from common.metrics import MultiScaleFIDMetric
from common.training import EarlyStopping, MetricCallback, RunConfigCallback, resolve_precision
from common.transforms import AddGaussianNoise, RescaleToMinusOneOne
from common.visualization import SampleGridCallback, save_image_grid
import yaml


def test_transforms_are_picklable_and_bounded():
    train_tf, val_tf = build_mnist_transforms(noise_std=0.15)
    train_tf_roundtrip = pickle.loads(pickle.dumps(train_tf))
    val_tf_roundtrip = pickle.loads(pickle.dumps(val_tf))

    rescale = pickle.loads(pickle.dumps(RescaleToMinusOneOne()))
    noise = pickle.loads(pickle.dumps(AddGaussianNoise(std=0.15)))

    zeros = torch.zeros(1, 28, 28)
    ones = torch.ones(1, 28, 28)
    assert torch.allclose(rescale(zeros), torch.full_like(zeros, -1.0))
    assert torch.allclose(rescale(ones), torch.full_like(ones, 1.0))

    noisy = noise(torch.zeros(4, 1, 28, 28))
    assert noisy.min().item() >= -1.0
    assert noisy.max().item() <= 1.0
    assert train_tf_roundtrip is not None and val_tf_roundtrip is not None


@pytest.mark.parametrize(
    ("num_images", "nrow", "expected_rows"),
    [(25, 5, 5), (50, 10, 5)],
)
def test_save_image_grid_writes_dense_png_with_expected_dimensions(
    tmp_path, num_images, nrow, expected_rows
):
    images = torch.rand(num_images, 1, 28, 28) * 2.0 - 1.0
    padding = 2
    out_path = save_image_grid(
        images, tmp_path / "grids" / "grid.png", nrow=nrow, padding=padding
    )
    assert out_path.exists()
    with Image.open(out_path) as img:
        expected_w = nrow * 28 + (nrow + 1) * padding
        expected_h = expected_rows * 28 + (expected_rows + 1) * padding
        assert img.size == (expected_w, expected_h)


def test_sample_grid_callback_conditional_during_training(tmp_path):
    pl.seed_everything(0)
    images = torch.rand(8, 1, 28, 28) * 2.0 - 1.0
    labels = torch.arange(8) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    net = CIGNWithChannelConditioning(
        data_channels=1, latent_dim=8, intermediate_dim=16, embedding_dim=5
    )
    module = IdempotentNetworkWithConditioning(prior=None, model=net, num_mismatches=1)
    cb = SampleGridCallback(
        output_dir=tmp_path / "cond_samples",
        every_n_epochs=1,
        conditional=True,
        num_classes=10,
        samples_per_class=2,
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[cb],
    )
    trainer.fit(module, loader)

    saved = tmp_path / "cond_samples" / "samples_epoch_0001.png"
    assert saved.exists()
    with Image.open(saved) as img:
        assert img.size == (10 * 28 + 11 * 2, 2 * 28 + 3 * 2)


class _DummyUnconditionalModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(1, 1, kernel_size=1)

    def forward(self, x):
        return torch.tanh(self.layer(x))

    def training_step(self, batch, batch_idx):
        x, _ = batch
        return (self(x) - x).abs().mean()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


def test_sample_grid_callback_unconditional_during_training(tmp_path):
    pl.seed_everything(0)
    images = torch.rand(4, 1, 28, 28) * 2.0 - 1.0
    labels = torch.zeros(4, dtype=torch.long)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    module = _DummyUnconditionalModule()
    cb = SampleGridCallback(
        output_dir=tmp_path / "uncond_samples",
        every_n_epochs=1,
        conditional=False,
        n_samples=25,
    )

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[cb],
    )
    trainer.fit(module, loader)

    saved = tmp_path / "uncond_samples" / "samples_epoch_0001.png"
    assert saved.exists()
    with Image.open(saved) as img:
        assert img.size == (5 * 28 + 6 * 2, 5 * 28 + 6 * 2)


def test_yaml_config_model_init_and_trainer_builder(tmp_path):
    cfg_path = tmp_path / "mnist_filter.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "conditioning": "filter",
                    "latent_dim": 8,
                    "intermediate_dim": 16,
                    "embedding_dim": 5,
                    "dropout": 0.2,
                },
                "loss": {
                    "idem_mismatch": {"weight": 8.0},
                    "num_mismatches": 2,
                    "tight_noise": {"weight": 2.5, "ratio_cap": 1.5},
                    "tight_mismatch": {"weight": 1.0, "ratio_cap": 1.5},
                },
                "training": {"out_dir": str(tmp_path)},
                "callbacks": {"sample_generation_every_n_epochs": 3},
            }
        ),
        encoding="utf-8",
    )
    config = load_train_config(cfg_path, default_mnist_config())

    module = train_main.initialize_model(config)
    assert isinstance(module.model, CIGNWithFilterConditioning)
    assert module.model.discriminator.dropout_1.p == pytest.approx(0.2)
    assert module.model.generator.dropout_1.p == pytest.approx(0.2)
    assert module.lidem_mismatch_w == 8.0
    assert module.num_mismatches == 2
    assert module.tightness_loss_ratio_cap_noise == pytest.approx(1.5)
    assert module.tightness_loss_ratio_cap_mismatch == pytest.approx(1.5)
    assert module.clamp_range is None

    # Dropout propagates across channel CIGN and vanilla IGN too
    for cond in ("channel", "none"):
        cond_cfg = default_mnist_config(conditioning=cond)
        cond_cfg.latent_dim = 8
        cond_cfg.intermediate_dim = 16
        cond_cfg.dropout = 0.25
        cond_module = train_main.initialize_model(cond_cfg)
        assert cond_module.model.discriminator.dropout_1.p == pytest.approx(0.25)
        assert cond_module.model.generator.dropout_1.p == pytest.approx(0.25)

    trainer = train_main.build_trainer(config, logging_timestamp=12345)
    assert any(isinstance(cb, SampleGridCallback) for cb in trainer.callbacks)
    assert any(isinstance(cb, RunConfigCallback) for cb in trainer.callbacks)
    assert any(isinstance(cb, EarlyStopping) for cb in trainer.callbacks)
    assert not any(isinstance(cb, MetricCallback) for cb in trainer.callbacks)

    # Opting into metric_every_n_epochs + monitor.metric wires MetricCallback + EarlyStopping + best.ckpt
    metric_cfg = default_mnist_config()
    metric_cfg.conditioning = "filter"
    metric_cfg.out_dir = str(tmp_path)
    metric_cfg.monitor_metric = "val/fid_768"
    metric_cfg.monitor_mode = "min"
    metric_cfg.metric_every_n_epochs = 5
    metric_cfg.early_stopping_patience = 0
    metric_trainer = train_main.build_trainer(metric_cfg, logging_timestamp=12346)
    metric_cbs = [cb for cb in metric_trainer.callbacks if isinstance(cb, MetricCallback)]
    assert len(metric_cbs) == 1
    assert metric_cbs[0].every_n_epochs == 5
    assert isinstance(metric_cbs[0].metric_fn, MultiScaleFIDMetric)
    assert metric_cbs[0].metric_fn.dims == (64, 192, 768)
    assert metric_cbs[0].metric_fn.samples_per_class == 250
    assert not any(isinstance(cb, EarlyStopping) for cb in metric_trainer.callbacks)
    assert resolve_precision("32-true") == "32-true"
    assert resolve_precision("auto") in {"16-mixed", "32-true"}


def test_model_checkpoint_uses_static_best_filename_without_version_suffix(tmp_path):
    class _DecreasingValLossModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def training_step(self, batch, batch_idx):
            return (self.w - 1.0).pow(2).mean()

        def validation_step(self, batch, batch_idx):
            # Strictly decreasing val/loss each epoch to force multiple best overwrites
            self.log("val/loss", 10.0 - float(self.current_epoch))

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    config = default_mnist_config(conditioning="none")
    config.num_epochs = 3
    config.out_dir = str(tmp_path)
    config.sample_generation_every_n_epochs = 0
    built = train_main.build_trainer(config, logging_timestamp=42)
    ckpt_cbs = built.checkpoint_callbacks
    assert len(ckpt_cbs) == 2
    assert ckpt_cbs[0].filename == "best"
    assert ckpt_cbs[0].save_top_k == 1
    assert ckpt_cbs[1].filename == "last"
    assert ckpt_cbs[1].monitor is None

    loader = DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=4)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=ckpt_cbs,
    )
    trainer.fit(_DecreasingValLossModule(), loader, loader)

    ckpt_files = sorted(p.name for p in (tmp_path / "checkpoints_vanilla_ign" / "42").glob("*.ckpt"))
    assert ckpt_files == ["best.ckpt", "last.ckpt"]
