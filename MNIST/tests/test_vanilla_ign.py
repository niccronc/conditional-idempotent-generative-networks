"""Unit and CPU training smoke tests for the vanilla IGN MNIST baseline."""

from PIL import Image
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from MNIST import main as train_main
from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.IGN_vanilla.model import VanillaIGN
from common.lightning_modules import VanillaIdempotentNetwork
from common.visualization import SampleGridCallback


@pytest.mark.parametrize(("latent_dim", "intermediate_dim"), [(32, 128), (64, 128)])
def test_vanilla_ign_forward_shapes_and_parameter_parity(latent_dim, intermediate_dim):
    torch.manual_seed(0)
    vanilla = VanillaIGN(
        data_channels=1, latent_dim=latent_dim, intermediate_dim=intermediate_dim
    ).eval()
    channel_cign = CIGNWithChannelConditioning(
        data_channels=1,
        latent_dim=latent_dim,
        intermediate_dim=intermediate_dim,
        embedding_dim=5,
    ).eval()

    x = torch.randn(2, 1, 28, 28)
    out = vanilla(x)

    assert out.shape == (2, 1, 28, 28)
    assert torch.all(out >= -1.0) and torch.all(out <= 1.0)

    vanilla_params = sum(p.numel() for p in vanilla.parameters())
    cign_params = sum(p.numel() for p in channel_cign.parameters())
    # Same DCGAN backbone without label embeddings or the +1 condition channel
    assert 0.9 * cign_params < vanilla_params < cign_params


def test_vanilla_ign_generate_n_no_grad():
    net = VanillaIGN(data_channels=1, latent_dim=8, intermediate_dim=16).eval()
    module = VanillaIdempotentNetwork(model=net)

    samples = module.generate_n(n=6, device=torch.device("cpu"))
    assert samples.shape == (6, 1, 28, 28)
    assert samples.requires_grad is False
    assert torch.isfinite(samples).all()


def test_vanilla_ign_cli_and_end_to_end_cpu_training_smoke(tmp_path):
    pl.seed_everything(0)

    args = train_main.argument_parser(
        [
            "-c",
            "none",
            "-ld",
            "8",
            "-id",
            "16",
            "-lr",
            "1e-3",
            "-b",
            "4",
            "-e",
            "1",
            "--out-dir",
            str(tmp_path),
            "--sample-generation-every-n-epochs",
            "1",
        ]
    )
    args.image_size = 28

    module = train_main.initialize_model(args)
    assert isinstance(module, VanillaIdempotentNetwork)
    assert isinstance(module.model, VanillaIGN)

    # Verify build_trainer wires an unconditional SampleGridCallback
    built_trainer = train_main.build_trainer(args, logging_timestamp=99999)
    grid_cbs = [cb for cb in built_trainer.callbacks if isinstance(cb, SampleGridCallback)]
    assert len(grid_cbs) == 1
    assert grid_cbs[0].conditional is False

    images = torch.rand(8, 1, 28, 28) * 2.0 - 1.0
    labels = torch.arange(8) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)

    initial_weights = {
        name: param.detach().clone() for name, param in module.model.named_parameters()
    }

    sample_dir = tmp_path / "vanilla_samples"
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        max_steps=2,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[
            SampleGridCallback(
                output_dir=sample_dir,
                every_n_epochs=1,
                conditional=False,
                n_samples=25,
            )
        ],
    )
    trainer.fit(module, loader, loader)

    assert trainer.global_step == 2

    # All three vanilla IGN loss terms must be finite
    module.eval()
    with torch.no_grad():
        losses = module.get_losses(images[:4])
    assert len(losses) == 3
    for loss_term in losses:
        assert torch.isfinite(loss_term).all()

    # Weights updated; frozen copy stayed untouched
    changed = [
        name
        for name, param in module.model.named_parameters()
        if not torch.equal(param.detach(), initial_weights[name])
    ]
    assert len(changed) > 0
    for param in module.model_copy.parameters():
        assert param.requires_grad is False
        assert param.grad is None

    # Dense 5x5 grid PNG saved
    saved_grid = sample_dir / "samples_epoch_0001.png"
    assert saved_grid.exists()
    with Image.open(saved_grid) as img:
        assert img.size == (5 * 28 + 6 * 2, 5 * 28 + 6 * 2)
