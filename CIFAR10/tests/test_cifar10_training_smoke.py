"""End-to-end CPU training smoke tests for CIFAR-10 Vanilla IGN, Channel CIGN, and Filter CIGN."""

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from CIFAR10 import main as cifar_main
from common.config import default_cifar10_config


@pytest.mark.parametrize("conditioning", ["none", "channel", "filter"])
def test_cifar10_end_to_end_cpu_training_smoke(conditioning, tmp_path):
    """Verify forward, backward, optimizer step, frozen-copy sync, and validation on CPU."""
    pl.seed_everything(0)

    config = default_cifar10_config()
    config.conditioning = conditioning
    config.latent_dim = 8
    config.intermediate_dim = 16
    config.embedding_dim = 4
    config.learning_rate = 1e-3
    config.num_epochs = 1
    config.num_mismatches = 2
    config.sample_generation_every_n_epochs = 0
    config.metric_every_n_epochs = 0
    config.out_dir = str(tmp_path)
    module = cifar_main.initialize_model(config)

    images = torch.rand(16, 3, 32, 32) * 2.0 - 1.0
    labels = torch.arange(16) % 10
    dataset = TensorDataset(images, labels)
    train_loader = DataLoader(dataset, batch_size=4, shuffle=False)
    val_loader = DataLoader(dataset, batch_size=4, shuffle=False)

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_loader, val_loader)

    val_loss = trainer.callback_metrics["val/loss"]
    assert torch.isfinite(val_loss)

    # Frozen copy must stay synchronized at validation and never require gradients
    for p_model, p_copy in zip(module.model.parameters(), module.model_copy.parameters()):
        assert not p_copy.requires_grad
        assert torch.allclose(p_model, p_copy)

    # Generation produces expected (N, 3, 32, 32) RGB outputs
    if conditioning == "none":
        samples = module.generate_n(n=3)
    else:
        samples = module.generate_n(n=3, label=5)
    assert samples.shape == (3, 3, 32, 32)
    assert torch.isfinite(samples).all()
