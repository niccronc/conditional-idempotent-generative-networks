"""Unit tests for the dataset-agnostic `common` package (including 3-channel RGB support)."""

import pickle

from PIL import Image
import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.metrics import to_inception_rgb
from common.ops import (
    apply_channel_mixer_1x1,
    batch_channel_wise_2d_convolution,
    batch_channel_wise_2d_transpose_convolution,
)
from common.training import (
    build_checkpoint_callbacks,
    clamped_tightness_loss,
    create_mismatched_pairs,
    sample_prior,
)
from common.transforms import AddGaussianNoise, RescaleToMinusOneOne
from common.visualization import SampleGridCallback, save_image_grid


class _TinyRGBConditionalNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        self.embed = nn.Embedding(num_classes, 3)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        bias = self.embed(y).view(-1, 3, 1, 1)
        return torch.tanh(self.conv(x) + bias), y


class _TinyRGBUnconditionalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor):
        return torch.tanh(self.conv(x))


def test_transforms_zero_noise_is_exact_identity_and_picklable():
    tf = pickle.loads(pickle.dumps(AddGaussianNoise(std=0.0)))
    rescale = pickle.loads(pickle.dumps(RescaleToMinusOneOne()))

    x = rescale(torch.rand(3, 32, 32))
    out = tf(x)
    assert torch.equal(out, x)


def test_common_ops_rgb_shapes():
    x = torch.randn(2, 3, 32, 32)
    k = torch.randn(2, 3, 4, 4)
    down = batch_channel_wise_2d_convolution(x, k, stride=2, padding=1)
    assert down.shape == (2, 3, 16, 16)

    up = batch_channel_wise_2d_transpose_convolution(down, k, stride=2, padding=1)
    assert up.shape == (2, 3, 32, 32)

    mixed = apply_channel_mixer_1x1(down, nn.Linear(3, 8))
    assert mixed.shape == (2, 8, 16, 16)


def test_rgb_visualization_and_inception_preprocessing(tmp_path):
    imgs = torch.rand(10, 3, 32, 32) * 2.0 - 1.0
    grid_path = save_image_grid(imgs, tmp_path / "rgb_grid.png", nrow=5, padding=2)
    assert grid_path.exists()
    with Image.open(grid_path) as im:
        assert im.mode == "RGB"
        assert im.size == (5 * 32 + 6 * 2, 2 * 32 + 3 * 2)

    rgb = to_inception_rgb(imgs)
    assert rgb.shape == (10, 3, 32, 32)
    assert rgb.min().item() >= 0.0 and rgb.max().item() <= 1.0


def test_lightning_modules_support_rgb_image_shape():
    cign = IdempotentNetworkWithConditioning(
        prior=None,
        model=_TinyRGBConditionalNet(num_classes=10),
        num_classes=10,
        num_mismatches=2,
        clamp_prior=False,
        image_shape=(3, 32, 32),
    )
    x = torch.randn(4, 3, 32, 32).clamp(-1.0, 1.0)
    y = torch.tensor([0, 1, 2, 3])
    losses = cign.get_losses(x, y)
    assert len(losses) == 5
    assert all(torch.isfinite(loss) for loss in losses)

    gen_cign = cign.generate_n(n=3, label=4)
    assert gen_cign.shape == (3, 3, 32, 32)

    vign = VanillaIdempotentNetwork(
        model=_TinyRGBUnconditionalNet(),
        clamp_prior=False,
        image_shape=(3, 32, 32),
    )
    v_losses = vign.get_losses(x)
    assert len(v_losses) == 3
    assert all(torch.isfinite(loss) for loss in v_losses)

    gen_vign = vign.generate_n(n=3)
    assert gen_vign.shape == (3, 3, 32, 32)


def test_sample_grid_callback_rgb_conditional_and_unconditional(tmp_path):
    class _DummyTrainer:
        is_global_zero = True
        current_epoch = 0

    cign = IdempotentNetworkWithConditioning(
        prior=None,
        model=_TinyRGBConditionalNet(num_classes=4),
        num_classes=4,
        clamp_prior=False,
        image_shape=(3, 32, 32),
    )
    cb_cign = SampleGridCallback(
        output_dir=tmp_path / "cign",
        every_n_epochs=1,
        conditional=True,
        num_classes=4,
        samples_per_class=2,
        image_shape=(3, 32, 32),
        clamp_range=None,
    )
    cb_cign.on_train_epoch_end(_DummyTrainer(), cign)
    assert (tmp_path / "cign" / "samples_epoch_0001.png").exists()

    vign = VanillaIdempotentNetwork(
        model=_TinyRGBUnconditionalNet(),
        clamp_prior=False,
        image_shape=(3, 32, 32),
    )
    cb_vign = SampleGridCallback(
        output_dir=tmp_path / "vign",
        every_n_epochs=1,
        conditional=False,
        n_samples=9,
        nrow=3,
        image_shape=(3, 32, 32),
        clamp_range=None,
    )
    cb_vign.on_train_epoch_end(_DummyTrainer(), vign)
    assert (tmp_path / "vign" / "samples_epoch_0001.png").exists()


def test_training_helpers_smoke():
    z = sample_prior((2, 3, 32, 32), device=torch.device("cpu"), clamp_range=None)
    assert z.shape == (2, 3, 32, 32)
    xm, ym = create_mismatched_pairs(z, torch.tensor([1, 7]), num_classes=10, num_mismatches=9)
    assert xm.shape == (18, 3, 32, 32)
    assert ym.shape == (18,)


def test_clamped_tightness_loss_bounds_outliers_and_detaches_rec():
    criterion = nn.L1Loss()
    rec_raw = torch.tensor(0.1, requires_grad=True)
    target = torch.zeros(2, 3, 4, 4)
    # Sample 0 has tiny error (0.02 << 0.15), sample 1 has huge outlier error (1.5 >> 0.15)
    pred = torch.zeros(2, 3, 4, 4)
    pred[0].fill_(0.02)
    pred[1].fill_(1.5)
    pred.requires_grad_(True)

    # None matches exact unclamped criterion
    unclamped = clamped_tightness_loss(pred, target, rec_raw, clamp_ratio=None, criterion=criterion)
    assert torch.allclose(unclamped, criterion(pred, target))

    # Ratio a=1.5 bounds each sample strictly below a * rec_raw = 0.15
    clamped = clamped_tightness_loss(pred, target, rec_raw, clamp_ratio=1.5, criterion=criterion)
    assert clamped.item() < 1.5 * rec_raw.item()
    assert clamped.item() < unclamped.item()

    clamped.backward()
    # Zero gradient leaks back into rec_raw
    assert rec_raw.grad is None
    # Healthy sample keeps strong gradient while outlier sample gradient saturates near 0
    grad_healthy = pred.grad[0].abs().mean().item()
    grad_outlier = pred.grad[1].abs().mean().item()
    assert grad_healthy > 100.0 * grad_outlier

    with pytest.raises(ValueError, match="tight_clamp_ratio must be > 0"):
        clamped_tightness_loss(pred.detach(), target, rec_raw.detach(), clamp_ratio=0.0, criterion=criterion)


def test_lightning_modules_accept_tight_clamp_ratio():
    x = torch.randn(4, 3, 32, 32).clamp(-1.0, 1.0)
    y = torch.tensor([0, 1, 2, 3])

    cign = IdempotentNetworkWithConditioning(
        prior=None,
        model=_TinyRGBConditionalNet(num_classes=10),
        num_classes=10,
        num_mismatches=2,
        clamp_prior=False,
        image_shape=(3, 32, 32),
        tight_clamp_ratio=1.5,
    )
    c_losses = cign.get_losses(x, y)
    assert all(torch.isfinite(loss) for loss in c_losses)

    vign = VanillaIdempotentNetwork(
        model=_TinyRGBUnconditionalNet(),
        clamp_prior=False,
        image_shape=(3, 32, 32),
        tight_clamp_ratio=1.5,
    )
    v_losses = vign.get_losses(x)
    assert all(torch.isfinite(loss) for loss in v_losses)

    with pytest.raises(ValueError, match="tight_clamp_ratio must be > 0"):
        VanillaIdempotentNetwork(model=_TinyRGBUnconditionalNet(), tight_clamp_ratio=-1.0)


def test_build_checkpoint_callbacks_updates_last_even_when_val_loss_worsens(tmp_path):
    class _WorseningValLossModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def training_step(self, batch, batch_idx):
            return (self.w - 10.0).pow(2).mean()

        def validation_step(self, batch, batch_idx):
            # Best val/loss occurs at epoch 0; epochs 1 and 2 strictly worsen
            self.log("val/loss", 1.0 + 4.0 * float(self.current_epoch))

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    callbacks = build_checkpoint_callbacks(ckpt_dir=tmp_path, monitor="val/loss", mode="min")
    assert len(callbacks) == 2
    assert callbacks[0].filename == "best"
    assert callbacks[1].filename == "last"
    assert callbacks[0].save_last is False
    assert callbacks[1].save_last is False

    loader = DataLoader(TensorDataset(torch.zeros(4, 1)), batch_size=4)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=3,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=callbacks,
    )
    trainer.fit(_WorseningValLossModule(), loader, loader)

    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == ["best.ckpt", "last.ckpt"]

    best_ckpt = torch.load(tmp_path / "best.ckpt", map_location="cpu", weights_only=False)
    last_ckpt = torch.load(tmp_path / "last.ckpt", map_location="cpu", weights_only=False)
    assert best_ckpt["epoch"] == 0
    assert last_ckpt["epoch"] == 2
    assert last_ckpt["global_step"] > best_ckpt["global_step"]
    assert not torch.allclose(best_ckpt["state_dict"]["w"], last_ckpt["state_dict"]["w"])
