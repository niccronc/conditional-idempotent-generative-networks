"""End-to-end CPU training smoke tests for channel and filter CIGN models."""

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.CIGN_filter.model_with_filter_conditioning import CIGNWithFilterConditioning
from common.lightning_modules import IdempotentNetworkWithConditioning


@pytest.mark.parametrize(
    "model_cls",
    [CIGNWithChannelConditioning, CIGNWithFilterConditioning],
)
def test_end_to_end_cpu_training_smoke(model_cls):
    """Verify forward, backward, optimizer step, and validation run cleanly on CPU."""
    pl.seed_everything(0)

    images = torch.rand(16, 1, 28, 28) * 2.0 - 1.0
    labels = torch.arange(16) % 10
    dataset = TensorDataset(images, labels)
    train_loader = DataLoader(dataset, batch_size=4, shuffle=False)
    val_loader = DataLoader(dataset, batch_size=4, shuffle=False)

    prior = torch.distributions.Normal(torch.zeros(1, 28, 28), torch.ones(1, 28, 28))
    net = model_cls(
        data_channels=1,
        latent_dim=8,
        intermediate_dim=16,
        embedding_dim=5,
    )
    module = IdempotentNetworkWithConditioning(prior=prior, model=net, lr=1e-3)

    initial_weights = {
        name: param.detach().clone() for name, param in module.model.named_parameters()
    }

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=2,
        limit_val_batches=1,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
    )
    trainer.fit(module, train_loader, val_loader)

    assert trainer.global_step == 2

    # Verify all five loss terms remain finite after training steps
    module.eval()
    with torch.no_grad():
        losses = module.get_losses(images[:4], labels[:4])
    assert len(losses) == 5
    for loss_term in losses:
        assert torch.isfinite(loss_term).all()

    # Verify trainable weights actually updated
    changed = [
        name
        for name, param in module.model.named_parameters()
        if not torch.equal(param.detach(), initial_weights[name])
    ]
    assert len(changed) > 0

    # Verify frozen copy kept requires_grad=False and accumulated no gradients
    for param in module.model_copy.parameters():
        assert param.requires_grad is False
        assert param.grad is None
