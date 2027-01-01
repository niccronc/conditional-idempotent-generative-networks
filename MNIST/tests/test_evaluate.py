"""Tests for in-memory multi-scale FID utilities and evaluate.py checkpoint pipeline."""

import json

import numpy as np
from PIL import Image
import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from MNIST import evaluate as eval_cli
from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.IGN_vanilla.model import VanillaIGN
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.metrics import (
    calculate_frechet_distance,
    compute_multiscale_fid,
    extract_multiscale_activations,
    summarize_per_class_fid,
    to_inception_rgb,
)


class _MockMultiScaleExtractor(nn.Module):
    """Lightweight offline substitute for InceptionV3 returning 3 spatial feature maps."""

    def __init__(self, dims=(4, 8, 12)):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(3, dim, kernel_size=3, padding=1) for dim in dims]
        )

    def forward(self, x: torch.Tensor):
        # Return 4D spatial feature maps (H, W > 1) to verify adaptive_avg_pool2d path
        return [conv(x) for conv in self.convs]


def test_to_inception_rgb_scales_quantizes_and_repeats_channels():
    x = torch.tensor([[[[-1.0, 0.0], [0.5, 1.0]]]])  # (1, 1, 2, 2)
    rgb = to_inception_rgb(x, value_range=(-1.0, 1.0), quantize_uint8=True)

    assert rgb.shape == (1, 3, 2, 2)
    assert rgb.dtype == torch.float32
    assert rgb.min().item() == pytest.approx(0.0)
    assert rgb.max().item() == pytest.approx(1.0)
    assert torch.equal(rgb[:, 0], rgb[:, 1]) and torch.equal(rgb[:, 1], rgb[:, 2])
    # Quantized values must lie on 0/255 .. 255/255 grid
    assert torch.allclose(rgb * 255.0, torch.round(rgb * 255.0))


def test_multiscale_fid_is_zero_for_identical_and_positive_for_shifted():
    torch.manual_seed(0)
    dims = (4, 8, 12)
    extractor = _MockMultiScaleExtractor(dims=dims)

    batch_a = torch.rand(32, 1, 28, 28) * 2.0 - 1.0
    batch_b = torch.clamp(batch_a + 0.5, -1.0, 1.0)

    acts_a = extract_multiscale_activations([batch_a], extractor, dims=dims)
    acts_b = extract_multiscale_activations([batch_b], extractor, dims=dims)

    for dim in dims:
        assert acts_a[dim].shape == (32, dim)

    same_fid = compute_multiscale_fid(acts_a, acts_a, dims=dims)
    diff_fid = compute_multiscale_fid(acts_a, acts_b, dims=dims)

    for dim in dims:
        key = f"FID_{dim}"
        assert same_fid[key] == pytest.approx(0.0, abs=1e-4)
        assert diff_fid[key] > 0.0


def test_summarize_per_class_fid_aggregates_mean_min_max():
    per_class = {
        0: {"FID_64": 1.0, "FID_192": 2.0},
        1: {"FID_64": 3.0, "FID_192": 6.0},
    }
    summary = summarize_per_class_fid(per_class, dims=(64, 192))
    assert summary["FID_64"] == {"mean": 2.0, "min": 1.0, "max": 3.0}
    assert summary["FID_192"] == {"mean": 4.0, "min": 2.0, "max": 6.0}


def test_evaluate_vanilla_ign_checkpoint_roundtrip_and_metrics(tmp_path):
    pl.seed_everything(0)
    dims = (4, 8, 12)
    device = torch.device("cpu")

    images = torch.rand(24, 1, 28, 28) * 2.0 - 1.0
    labels = torch.arange(24) % 10
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=4)

    net = VanillaIGN(data_channels=1, latent_dim=8, intermediate_dim=16)
    module = VanillaIdempotentNetwork(model=net, lr=1e-3)

    ckpt_path = tmp_path / "vanilla.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="none",
        latent_dim=8,
        intermediate_dim=16,
        device=device,
    )
    assert isinstance(loaded, VanillaIdempotentNetwork)

    out_dir = tmp_path / "eval_vanilla"
    results = eval_cli.evaluate_module(
        module=loaded,
        conditioning="none",
        val_dataset=dataset,
        out_dir=out_dir,
        device=device,
        dims=dims,
        num_samples=20,
        batch_size=8,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )

    assert (out_dir / "metrics.json").exists()
    saved_json = json.loads((out_dir / "metrics.json").read_text())
    assert set(saved_json["overall_fid"].keys()) == {"FID_4", "FID_8", "FID_12"}
    assert all(np.isfinite(v) for v in saved_json["overall_fid"].values())

    grid_path = out_dir / "vanilla_ign_grid_5x5.png"
    assert grid_path.exists()
    with Image.open(grid_path) as img:
        assert img.size == (5 * 28 + 6 * 2, 5 * 28 + 6 * 2)
    assert "Overall FID" in eval_cli.format_metrics_summary(results)


def test_evaluate_cign_checkpoint_wcfid_overall_and_grid(tmp_path):
    pl.seed_everything(0)
    dims = (4, 8)
    num_classes = 3
    device = torch.device("cpu")

    # 12 samples per class so sample covariance is well-conditioned for dims=(4, 8)
    images = torch.rand(num_classes * 12, 1, 28, 28) * 2.0 - 1.0
    labels = torch.arange(num_classes).repeat_interleave(12)
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=6)

    net = CIGNWithChannelConditioning(
        data_channels=1,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=5,
        num_classes=num_classes,
    )
    module = IdempotentNetworkWithConditioning(
        prior=None,
        model=net,
        lr=1e-3,
        num_classes=num_classes,
        num_mismatches=1,
    )

    ckpt_path = tmp_path / "cign_channel.ckpt"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, loader)
    trainer.save_checkpoint(str(ckpt_path))

    loaded = eval_cli.load_trained_module(
        ckpt_path=ckpt_path,
        conditioning="channel",
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=5,
        num_classes=num_classes,
        device=device,
    )
    assert isinstance(loaded, IdempotentNetworkWithConditioning)

    out_dir = tmp_path / "eval_cign"
    results = eval_cli.evaluate_module(
        module=loaded,
        conditioning="channel",
        val_dataset=dataset,
        out_dir=out_dir,
        device=device,
        dims=dims,
        samples_per_class=12,
        batch_size=6,
        num_classes=num_classes,
        feature_extractor=_MockMultiScaleExtractor(dims=dims),
    )

    assert set(results["overall_fid"].keys()) == {"FID_4", "FID_8"}
    assert set(results["wcfid"].keys()) == {"FID_4", "FID_8"}
    assert len(results["per_class_fid"]) == num_classes
    for key in ("FID_4", "FID_8"):
        stats = results["wcfid"][key]
        assert stats["min"] <= stats["mean"] <= stats["max"]

    grid_path = out_dir / f"cign_channel_grid_5x{num_classes}.png"
    assert grid_path.exists()
    with Image.open(grid_path) as img:
        assert img.size == (num_classes * 28 + (num_classes + 1) * 2, 5 * 28 + 6 * 2)
    assert "Within-Class FID" in eval_cli.format_metrics_summary(results)


def test_calculate_frechet_distance_matches_known_gaussian_and_pytorch_fid():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(64, 8))
    b = rng.normal(loc=0.5, scale=1.2, size=(64, 8))
    mu1, sigma1 = np.mean(a, axis=0), np.cov(a, rowvar=False)
    mu2, sigma2 = np.mean(b, axis=0), np.cov(b, rowvar=False)

    val = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
    assert val > 0.0
    assert calculate_frechet_distance(mu1, sigma1, mu1, sigma1) == pytest.approx(0.0, abs=1e-5)

    # Cross-check against pytorch-fid when running on SciPy < 1.18
    from pytorch_fid.fid_score import calculate_frechet_distance as ref_fid

    try:
        ref_val = float(ref_fid(mu1, sigma1, mu2, sigma2))
    except TypeError:
        pass
    else:
        assert val == pytest.approx(ref_val, rel=1e-5, abs=1e-5)


def test_evaluate_skip_fid_mode(tmp_path):
    net = VanillaIGN(data_channels=1, latent_dim=8, intermediate_dim=16).eval()
    module = VanillaIdempotentNetwork(model=net)
    results = eval_cli.evaluate_module(
        module=module,
        conditioning="none",
        val_dataset=None,
        out_dir=tmp_path / "grid_only",
        device=torch.device("cpu"),
        skip_fid=True,
    )
    assert "overall_fid" not in results
    assert (tmp_path / "grid_only" / "vanilla_ign_grid_5x5.png").exists()


def test_mnist_channel_cign_cond_channels_forward_and_cli():
    defaults = eval_cli.argument_parser(["--ckpt", "dummy.ckpt"])
    assert defaults.cond_channels == 1
    parsed = eval_cli.argument_parser(
        ["--ckpt", "dummy.ckpt", "-c", "channel", "--cond-channels", "4"]
    )
    assert parsed.cond_channels == 4

    torch.manual_seed(0)
    net = CIGNWithChannelConditioning(
        data_channels=1,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=5,
        cond_channels=4,
    ).eval()
    assert net.discriminator.conv_1.in_channels == 5
    assert net.generator.conv_1.in_channels == 20
    x = torch.randn(4, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3])
    out, out_y = net(x, y)
    assert out.shape == (4, 1, 28, 28)
    assert torch.equal(out_y, y)
    assert torch.all(out >= -1.0) and torch.all(out <= 1.0)
