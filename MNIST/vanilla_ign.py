"""PyTorch Lightning module for unconditional (vanilla) Idempotent Generative Networks."""

from copy import deepcopy
from typing import Optional, Sequence, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.nn import L1Loss
from torch.optim import AdamW

from utils.training import freeze_model, sample_prior, sync_frozen_model


class VanillaIdempotentNetwork(pl.LightningModule):
    """Unconditional IGN baseline matching Shocher et al. (ICLR 2024).

    Optimizes the three-term objective:
        L = w_rec * L_rec + w_idem * L_idem + w_tight * L_tight
    where ``L_tight`` is negated and gradients flow through the frozen copy
    ``model_copy`` / stop-gradient identically to CIGN.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        criterion: Optional[nn.Module] = None,
        lrec_w: float = 20.0,
        lidem_w: float = 20.0,
        ltight_w: float = 2.5,
        clamp_prior: bool = True,
        image_shape: Sequence[int] = (1, 28, 28),
    ):
        super().__init__()
        self.model = model
        self.model_copy = freeze_model(deepcopy(model))

        self.lr = lr
        self.criterion = L1Loss() if criterion is None else criterion
        self.lrec_w = lrec_w
        self.lidem_w = lidem_w
        self.ltight_w = ltight_w
        self.clamp_range: Optional[Tuple[float, float]] = (
            (-1.0, 1.0) if clamp_prior else None
        )
        self.image_shape = tuple(image_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def configure_optimizers(self):
        return AdamW(self.model.parameters(), lr=self.lr, betas=(0.5, 0.999))

    def on_validation_epoch_start(self) -> None:
        sync_frozen_model(self.model, self.model_copy)

    def on_test_epoch_start(self) -> None:
        sync_frozen_model(self.model, self.model_copy)

    def get_losses(
        self,
        x: torch.Tensor,
        sync_copy: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if sync_copy:
            sync_frozen_model(self.model, self.model_copy)

        x_noise = sample_prior(
            x.shape,
            device=x.device,
            dtype=x.dtype,
            clamp_range=self.clamp_range,
        )

        fx = self(x)
        fnoise = self(x_noise)
        fnoise_d = fnoise.detach()

        l_rec = self.lrec_w * self.criterion(fx, x)
        l_idem = self.lidem_w * self.criterion(self.model_copy(fnoise), fnoise)
        l_tight = -self.ltight_w * self.criterion(self(fnoise_d), fnoise_d)

        return l_rec, l_idem, l_tight

    def _shared_step(self, batch, stage: str, sync_copy: bool) -> torch.Tensor:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        l_rec, l_idem, l_tight = self.get_losses(x, sync_copy=sync_copy)
        loss = l_rec + l_idem + l_tight

        sync_dist = bool(self._trainer is not None and self.trainer.world_size > 1)
        self.log_dict(
            {
                f"{stage}/loss_rec": l_rec,
                f"{stage}/loss_idem": l_idem,
                f"{stage}/loss_tight": l_tight,
                f"{stage}/loss": loss,
            },
            sync_dist=sync_dist,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="train", sync_copy=True)

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, stage="val", sync_copy=False)

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, stage="test", sync_copy=False)

    @torch.no_grad()
    def generate_n(
        self,
        n: int,
        device: Optional[torch.device] = None,
        image_shape: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        param = next(self.model.parameters())
        target_device = param.device if device is None else torch.device(device)
        shape = self.image_shape if image_shape is None else tuple(image_shape)
        z = sample_prior(
            (n, *shape),
            device=target_device,
            dtype=param.dtype,
            clamp_range=self.clamp_range,
        )
        return self(z)
