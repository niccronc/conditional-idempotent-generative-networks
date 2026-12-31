"""Unit and integration tests for common.losses (SSIMLoss and L1SSIMLoss)."""

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from CIFAR10.IGN_vanilla.model import VanillaIGN
from CIFAR10.evaluate import load_trained_module
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.losses import L1SSIMLoss, SSIMLoss, build_criterion
from common.training import clamped_tightness_loss


class _TinyUnconditionalNet(nn.Module):
    def __init__(self, channels: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.conv(x))


class _TinyConditionalNet(nn.Module):
    def __init__(self, channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.emb = nn.Embedding(num_classes, channels)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        bias = self.emb(y).unsqueeze(-1).unsqueeze(-1)
        return torch.tanh(self.conv(x) + bias), y


@pytest.mark.parametrize("shape", [(4, 1, 28, 28), (4, 3, 32, 32)])
def test_identity_is_zero(shape):
    torch.manual_seed(0)
    x = torch.empty(shape).uniform_(-1.0, 1.0)

    ssim_loss = SSIMLoss()
    l1_ssim_loss = L1SSIMLoss(ssim_weight=0.5)

    assert torch.isclose(ssim_loss(x, x), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(l1_ssim_loss(x, x), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(ssim_loss.per_sample(x, x), torch.zeros(shape[0]), atol=1e-6)
    assert torch.allclose(l1_ssim_loss.per_sample(x, x), torch.zeros(shape[0]), atol=1e-6)


def test_symmetry_and_non_negativity():
    torch.manual_seed(1)
    a = torch.empty(4, 3, 32, 32).uniform_(-1.0, 1.0)
    b = torch.empty(4, 3, 32, 32).uniform_(-1.0, 1.0)

    ssim_loss = SSIMLoss()
    l1_ssim_loss = L1SSIMLoss(ssim_weight=0.5)

    assert torch.isclose(ssim_loss(a, b), ssim_loss(b, a), atol=1e-6)
    assert torch.isclose(l1_ssim_loss(a, b), l1_ssim_loss(b, a), atol=1e-6)
    assert ssim_loss(a, b).item() >= 0.0
    assert l1_ssim_loss(a, b).item() >= 0.0


def test_blur_sensitivity():
    # High-contrast checkerboard target with zero mean in [-1, 1]
    grid_y, grid_x = torch.meshgrid(
        torch.arange(32), torch.arange(32), indexing="ij"
    )
    checker = (((grid_y // 4 + grid_x // 4) % 2) * 2.0 - 1.0).float()
    target = checker.unsqueeze(0).unsqueeze(0).expand(2, 3, 32, 32).clone()

    # Flat blurry mean-matched prediction vs mildly scaled sharp prediction
    blurry = torch.zeros_like(target)
    mildly_perturbed = target * 0.9

    ssim_loss = SSIMLoss()
    loss_blurry = ssim_loss(blurry, target).item()
    loss_sharp = ssim_loss(mildly_perturbed, target).item()

    assert loss_blurry > 0.5
    assert loss_blurry > loss_sharp * 10.0


def test_l1_ssim_weight_endpoints_and_blend():
    torch.manual_seed(2)
    pred = torch.empty(4, 3, 32, 32).uniform_(-1.0, 1.0)
    target = torch.empty(4, 3, 32, 32).uniform_(-1.0, 1.0)

    l1 = nn.L1Loss()(pred, target)
    ssim = SSIMLoss()(pred, target)

    assert torch.isclose(L1SSIMLoss(ssim_weight=0.0)(pred, target), l1, atol=1e-6)
    assert torch.isclose(L1SSIMLoss(ssim_weight=1.0)(pred, target), ssim, atol=1e-6)

    alpha = 0.35
    expected = (1.0 - alpha) * l1 + alpha * ssim
    assert torch.isclose(L1SSIMLoss(ssim_weight=alpha)(pred, target), expected, atol=1e-6)


def test_per_sample_and_reduction_none():
    torch.manual_seed(3)
    target = torch.empty(3, 3, 32, 32).uniform_(-1.0, 1.0)
    pred = target.clone()
    pred[1] = 0.0  # flat gray blur
    pred[2] = -target[2]  # inverted contrast

    for loss_cls in (SSIMLoss, L1SSIMLoss):
        mean_loss = loss_cls(reduction="mean")
        none_loss = loss_cls(reduction="none")

        per_sample = mean_loss.per_sample(pred, target)
        none_out = none_loss(pred, target)

        assert per_sample.shape == (3,)
        assert torch.allclose(per_sample, none_out, atol=1e-6)
        assert torch.isclose(per_sample.mean(), mean_loss(pred, target), atol=1e-6)
        assert torch.isclose(per_sample[0], torch.tensor(0.0), atol=1e-6)
        assert per_sample[1].item() > 0.0
        assert per_sample[2].item() > per_sample[1].item()


def test_data_range_affine_invariance():
    torch.manual_seed(4)
    a_unit = torch.rand(2, 3, 32, 32)
    b_unit = torch.rand(2, 3, 32, 32)

    loss_unit = SSIMLoss(data_range=1.0)(a_unit, b_unit)
    loss_scaled = SSIMLoss(data_range=2.0)(a_unit * 2.0, b_unit * 2.0)
    loss_signed = SSIMLoss(data_range=(-1.0, 1.0))(a_unit * 2.0 - 1.0, b_unit * 2.0 - 1.0)

    assert torch.isclose(loss_unit, loss_scaled, atol=1e-5)
    assert torch.isclose(loss_unit, loss_signed, atol=1e-5)


def test_gradient_flow_and_float16_stability():
    torch.manual_seed(5)
    target = torch.empty(2, 3, 32, 32).uniform_(-1.0, 1.0)

    for loss_fn in (SSIMLoss(), L1SSIMLoss(ssim_weight=0.5)):
        pred = torch.empty(2, 3, 32, 32).uniform_(-1.0, 1.0).requires_grad_(True)
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum().item() > 0.0

        # Half-precision AMP stability check
        pred_fp16 = pred.detach().half().requires_grad_(True)
        loss_fp16 = loss_fn(pred_fp16, target.half())
        assert torch.isfinite(loss_fp16)
        loss_fp16.backward()
        assert pred_fp16.grad is not None
        assert torch.isfinite(pred_fp16.grad).all()


def test_validation_errors():
    with pytest.raises(ValueError, match="data_range"):
        SSIMLoss(data_range=0.0)
    with pytest.raises(ValueError, match="data_range"):
        SSIMLoss(data_range=(1.0, -1.0))
    with pytest.raises(ValueError, match="data_range"):
        SSIMLoss(data_range=(0.5, 0.5))
    with pytest.raises(ValueError, match="sigma"):
        SSIMLoss(sigma=-1.0)
    with pytest.raises(ValueError, match="reduction"):
        SSIMLoss(reduction="sum")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ssim_weight"):
        L1SSIMLoss(ssim_weight=-0.1)
    with pytest.raises(ValueError, match="ssim_weight"):
        L1SSIMLoss(ssim_weight=1.1)

    loss_fn = SSIMLoss()
    with pytest.raises(ValueError):
        loss_fn(torch.zeros(4, 32, 32), torch.zeros(4, 32, 32))
    with pytest.raises(ValueError):
        loss_fn(torch.zeros(2, 3, 32, 32), torch.zeros(2, 1, 32, 32))


def test_clamped_tightness_loss_uses_per_sample_for_ssim():
    torch.manual_seed(6)
    target = torch.empty(2, 3, 32, 32).uniform_(-1.0, 1.0)
    pred = target.clone()
    pred[1] = -target[1]  # sample 0 has 0 loss, sample 1 has huge loss

    criterion = L1SSIMLoss(ssim_weight=0.5)
    rec_raw = torch.tensor(0.05)
    clamp_ratio = 1.5
    scale = rec_raw * clamp_ratio

    clamped = clamped_tightness_loss(
        pred, target, rec_loss_raw=rec_raw, clamp_ratio=clamp_ratio, criterion=criterion
    )

    per_sample = criterion.per_sample(pred, target)
    expected_per_sample_clamp = (torch.tanh(per_sample / scale) * scale).mean()
    batch_mean_clamp = torch.tanh(per_sample.mean() / scale) * scale

    assert torch.isclose(clamped, expected_per_sample_clamp, atol=1e-6)
    # Per-sample clamping differs strictly from clamping the batch mean
    assert not torch.isclose(clamped, batch_mean_clamp, atol=1e-3)


def test_lightning_modules_accept_ssim_and_l1_ssim_criteria():
    torch.manual_seed(7)
    x = torch.empty(4, 3, 32, 32).uniform_(-1.0, 1.0)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    vanilla = VanillaIdempotentNetwork(
        model=_TinyUnconditionalNet(channels=3),
        criterion=L1SSIMLoss(ssim_weight=0.5),
        image_shape=(3, 32, 32),
        tightness_loss_ratio_cap=1.5,
    )
    l_rec, l_idem, l_tight = vanilla.get_losses(x)
    total_v = l_rec + l_idem + l_tight
    assert all(torch.isfinite(t) for t in (l_rec, l_idem, l_tight, total_v))
    total_v.backward()

    cond = IdempotentNetworkWithConditioning(
        prior=None,
        model=_TinyConditionalNet(channels=3, num_classes=10),
        criterion=SSIMLoss(),
        num_classes=10,
        num_mismatches=2,
        image_shape=(3, 32, 32),
        tightness_loss_ratio_cap=1.5,
    )
    losses = cond.get_losses(x, y)
    total_c = sum(losses)
    assert all(torch.isfinite(t) for t in (*losses, total_c))
    total_c.backward()


def test_build_criterion_variants_and_validation():
    l1 = build_criterion("l1")
    assert isinstance(l1, nn.L1Loss)

    ssim = build_criterion("ssim", ssim_sigma=0.8)
    assert isinstance(ssim, SSIMLoss)
    assert ssim.sigma == pytest.approx(0.8)
    assert ssim.data_range == (-1.0, 1.0)

    combo = build_criterion("l1_ssim", ssim_weight=0.5, ssim_sigma=0.8)
    assert isinstance(combo, L1SSIMLoss)
    assert combo.ssim_weight == pytest.approx(0.5)
    assert combo.sigma == pytest.approx(0.8)
    assert combo.data_range == (-1.0, 1.0)

    with pytest.raises(ValueError, match="criterion"):
        build_criterion("mse")


def test_evaluate_loads_l1_ssim_checkpoint_cleanly(tmp_path):
    net = VanillaIGN(data_channels=3, latent_dim=8, intermediate_dim=16, dropout_prob=0.15)
    module = VanillaIdempotentNetwork(
        model=net,
        criterion=L1SSIMLoss(ssim_weight=0.5, sigma=0.8),
        image_shape=(3, 32, 32),
        tightness_loss_ratio_cap=1.5,
    )
    loader = DataLoader(TensorDataset(torch.randn(4, 3, 32, 32), torch.zeros(4, dtype=torch.long)), batch_size=2)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    ckpt_path = tmp_path / "best.ckpt"
    trainer.save_checkpoint(str(ckpt_path))

    loaded = load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="none",
        latent_dim=8,
        intermediate_dim=16,
        dropout=0.15,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        out = loaded(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 3, 32, 32)


def test_lightning_modules_per_term_criteria_and_calibrated_tightness_cap():
    torch.manual_seed(11)
    x = torch.empty(4, 3, 32, 32).uniform_(-1.0, 1.0)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # Vanilla IGN: L1+SSIM only on L_rec, pure L1 on L_idem and L_tight (with L1-calibrated cap)
    rec_crit = L1SSIMLoss(ssim_weight=0.1, sigma=0.8)
    l1 = nn.L1Loss()
    vanilla = VanillaIdempotentNetwork(
        model=_TinyUnconditionalNet(channels=3),
        rec_criterion=rec_crit,
        idem_criterion=l1,
        tight_criterion=l1,
        image_shape=(3, 32, 32),
        tightness_loss_ratio_cap=1.5,
    )
    torch.manual_seed(42)
    l_rec, l_idem, l_tight = vanilla.get_losses(x)
    with torch.no_grad():
        fx = vanilla(x)
        expected_rec = vanilla.lrec_w * rec_crit(fx, x)
        # Re-sample the exact same noise to verify tight cap uses L1(fx, x), not L1SSIM(fx, x)
        torch.manual_seed(42)
        x_noise = torch.randn_like(x)
        fnoise = vanilla(x_noise)
        expected_tight = -vanilla.ltight_w * clamped_tightness_loss(
            vanilla(fnoise),
            fnoise,
            rec_loss_raw=l1(fx, x),
            clamp_ratio=1.5,
            criterion=l1,
        )
    assert torch.isclose(l_rec, expected_rec, atol=1e-6)
    assert torch.isclose(l_tight, expected_tight, atol=1e-6)
    (l_rec + l_idem + l_tight).backward()

    # CIGN: independent per-term criteria and independent noise vs mismatch tightness caps
    cond = IdempotentNetworkWithConditioning(
        prior=None,
        model=_TinyConditionalNet(channels=3, num_classes=10),
        rec_criterion=L1SSIMLoss(ssim_weight=0.1, sigma=0.8),
        idem_noise_criterion=nn.L1Loss(),
        tight_noise_criterion=nn.L1Loss(),
        idem_mismatch_criterion=L1SSIMLoss(ssim_weight=0.2, sigma=0.8),
        tight_mismatch_criterion=nn.L1Loss(),
        tightness_loss_ratio_cap_noise=1.5,
        tightness_loss_ratio_cap_mismatch=2.0,
        num_classes=10,
        num_mismatches=2,
        image_shape=(3, 32, 32),
    )
    assert cond.tightness_loss_ratio_cap_noise == pytest.approx(1.5)
    assert cond.tightness_loss_ratio_cap_mismatch == pytest.approx(2.0)
    losses = cond.get_losses(x, y)
    total_c = sum(losses)
    assert all(torch.isfinite(t) for t in (*losses, total_c))
    total_c.backward()
