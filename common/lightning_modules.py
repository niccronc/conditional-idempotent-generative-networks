"""Dataset-agnostic PyTorch Lightning modules for Vanilla IGN and CIGN."""

from copy import deepcopy
from typing import Optional, Sequence, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.nn import L1Loss
from torch.optim import AdamW

from common.training import (
    clamped_tightness_loss,
    create_mismatched_pairs,
    freeze_model,
    sample_prior,
    sync_frozen_model,
)


def _validate_ratio_cap(name: str, value: Optional[float]) -> None:
    if value is not None and value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}.")


class IdempotentNetworkWithConditioning(pl.LightningModule):
    """Conditional Idempotent Generative Network (CIGN) Lightning module."""

    def __init__(
        self,
        prior,
        model: nn.Module,
        lr: float = 1e-4,
        criterion: Optional[nn.Module] = None,
        lrec_w: float = 20.0,  # reconstruction loss weight
        lidem_noise_w: float = 20.0,  # idempotent loss weight for noisy samples
        ltight_noise_w: float = 2.5,  # tightness loss weight for noisy samples
        lidem_mismatch_w: float = 3.0,  # idempotent loss weight for mismatched samples
        ltight_mismatch_w: float = 1.0,  # tightness loss weight for mismatched samples
        num_classes: int = 10,
        num_mismatches: Optional[int] = None,
        image_shape: Optional[Sequence[int]] = None,
        tightness_loss_ratio_cap: Optional[float] = None,
        rec_criterion: Optional[nn.Module] = None,
        idem_noise_criterion: Optional[nn.Module] = None,
        tight_noise_criterion: Optional[nn.Module] = None,
        idem_mismatch_criterion: Optional[nn.Module] = None,
        tight_mismatch_criterion: Optional[nn.Module] = None,
        tightness_loss_ratio_cap_noise: Optional[float] = None,
        tightness_loss_ratio_cap_mismatch: Optional[float] = None,
    ):
        super().__init__()
        _validate_ratio_cap("tightness_loss_ratio_cap", tightness_loss_ratio_cap)
        _validate_ratio_cap(
            "tightness_loss_ratio_cap_noise", tightness_loss_ratio_cap_noise
        )
        _validate_ratio_cap(
            "tightness_loss_ratio_cap_mismatch", tightness_loss_ratio_cap_mismatch
        )

        self.prior = prior
        self.model = model
        self.model_copy = freeze_model(deepcopy(model))

        self.lr = lr
        base_criterion = L1Loss() if criterion is None else criterion
        self.criterion = base_criterion
        self.rec_criterion = (
            base_criterion if rec_criterion is None else rec_criterion
        )
        self.idem_noise_criterion = (
            base_criterion if idem_noise_criterion is None else idem_noise_criterion
        )
        self.tight_noise_criterion = (
            base_criterion if tight_noise_criterion is None else tight_noise_criterion
        )
        self.idem_mismatch_criterion = (
            base_criterion
            if idem_mismatch_criterion is None
            else idem_mismatch_criterion
        )
        self.tight_mismatch_criterion = (
            base_criterion
            if tight_mismatch_criterion is None
            else tight_mismatch_criterion
        )

        self.lrec_w = lrec_w
        self.lidem_noise_w = lidem_noise_w
        self.ltight_noise_w = ltight_noise_w
        self.lidem_mismatch_w = lidem_mismatch_w
        self.ltight_mismatch_w = ltight_mismatch_w
        self.num_classes = num_classes
        self.num_mismatches = num_mismatches
        self.tightness_loss_ratio_cap = tightness_loss_ratio_cap
        self.tightness_loss_ratio_cap_noise = (
            tightness_loss_ratio_cap
            if tightness_loss_ratio_cap_noise is None
            else tightness_loss_ratio_cap_noise
        )
        self.tightness_loss_ratio_cap_mismatch = (
            tightness_loss_ratio_cap
            if tightness_loss_ratio_cap_mismatch is None
            else tightness_loss_ratio_cap_mismatch
        )
        self.clamp_range: Optional[Tuple[float, float]] = None
        if image_shape is not None:
            self.image_shape: Tuple[int, ...] = tuple(image_shape)
        elif prior is not None:
            self.image_shape = tuple(prior.batch_shape)
        else:
            self.image_shape = (1, 28, 28)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        return self.model(x, y)

    def configure_optimizers(self):
        return AdamW(self.model.parameters(), lr=self.lr, betas=(0.5, 0.999))

    def on_validation_epoch_start(self) -> None:
        sync_frozen_model(self.model, self.model_copy)

    def on_test_epoch_start(self) -> None:
        sync_frozen_model(self.model, self.model_copy)

    def _rec_scale_for(
        self,
        tight_criterion: nn.Module,
        fx: torch.Tensor,
        x: torch.Tensor,
        rec_raw: torch.Tensor,
    ) -> torch.Tensor:
        """Compute detached reconstruction scale in ``tight_criterion``'s metric."""
        if tight_criterion is self.rec_criterion:
            return rec_raw
        with torch.no_grad():
            return tight_criterion(fx, x)

    def get_losses(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sync_copy: bool = True,
    ):
        if sync_copy:
            sync_frozen_model(self.model, self.model_copy)

        # Sample noisy inputs and random conditions directly on device
        x_noise = sample_prior(
            x.shape,
            device=x.device,
            dtype=x.dtype,
            clamp_range=self.clamp_range,
        )
        y_noise = torch.randint(0, self.num_classes, (x.shape[0],), device=x.device)

        # Create mismatched (image, wrong_label) pairs directly on device
        x_mismatch, y_mismatch = self._create_additional_pairs_batch(x, y)

        # Forward passes
        fx, _ = self(x, y)
        fnoise, _ = self(x_noise, y_noise)
        fnoise_d = fnoise.detach()
        fmismatch, _ = self(x_mismatch, y_mismatch)
        fmismatch_d = fmismatch.detach()

        rec_raw = self.rec_criterion(fx, x)
        l_rec = self.lrec_w * rec_raw
        l_noise_idem = self.lidem_noise_w * self.idem_noise_criterion(
            self.model_copy(fnoise, y_noise)[0], fnoise
        )
        noise_rec_scale = self._rec_scale_for(
            self.tight_noise_criterion, fx, x, rec_raw
        )
        l_noise_tight = -self.ltight_noise_w * clamped_tightness_loss(
            self(fnoise_d, y_noise)[0],
            fnoise_d,
            rec_loss_raw=noise_rec_scale,
            clamp_ratio=self.tightness_loss_ratio_cap_noise,
            criterion=self.tight_noise_criterion,
        )
        l_mismatch_idem = self.lidem_mismatch_w * self.idem_mismatch_criterion(
            self.model_copy(fmismatch, y_mismatch)[0], fmismatch
        )
        mismatch_rec_scale = (
            noise_rec_scale
            if self.tight_mismatch_criterion is self.tight_noise_criterion
            else self._rec_scale_for(self.tight_mismatch_criterion, fx, x, rec_raw)
        )
        l_mismatch_tight = -self.ltight_mismatch_w * clamped_tightness_loss(
            self(fmismatch_d, y_mismatch)[0],
            fmismatch_d,
            rec_loss_raw=mismatch_rec_scale,
            clamp_ratio=self.tightness_loss_ratio_cap_mismatch,
            criterion=self.tight_mismatch_criterion,
        )

        return l_rec, l_noise_idem, l_noise_tight, l_mismatch_idem, l_mismatch_tight

    def _shared_step(self, batch, stage: str, sync_copy: bool):
        x, y = batch
        l_rec, l_noise_idem, l_noise_tight, l_mismatch_idem, l_mismatch_tight = (
            self.get_losses(x, y, sync_copy=sync_copy)
        )
        loss = l_rec + l_noise_idem + l_noise_tight + l_mismatch_idem + l_mismatch_tight

        sync_dist = bool(self._trainer is not None and self.trainer.world_size > 1)
        self.log_dict(
            {
                f"{stage}/loss_rec": l_rec,
                f"{stage}/loss_idem_noise": l_noise_idem,
                f"{stage}/loss_tight_noise": l_noise_tight,
                f"{stage}/loss_idem_mismatch": l_mismatch_idem,
                f"{stage}/loss_tight_mismatch": l_mismatch_tight,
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
        label: int,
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
        y = torch.full((n,), label, dtype=torch.long, device=target_device)
        return self(z, y)[0]

    def _create_additional_pairs_batch(
        self, batch_x: torch.Tensor, batch_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create mismatched ``(x, y')`` pairs via the vectorized utility."""
        return create_mismatched_pairs(
            batch_x,
            batch_y,
            num_classes=self.num_classes,
            num_mismatches=self.num_mismatches,
        )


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
        image_shape: Sequence[int] = (1, 28, 28),
        tightness_loss_ratio_cap: Optional[float] = None,
        rec_criterion: Optional[nn.Module] = None,
        idem_criterion: Optional[nn.Module] = None,
        tight_criterion: Optional[nn.Module] = None,
    ):
        super().__init__()
        _validate_ratio_cap("tightness_loss_ratio_cap", tightness_loss_ratio_cap)
        self.model = model
        self.model_copy = freeze_model(deepcopy(model))

        self.lr = lr
        base_criterion = L1Loss() if criterion is None else criterion
        self.criterion = base_criterion
        self.rec_criterion = (
            base_criterion if rec_criterion is None else rec_criterion
        )
        self.idem_criterion = (
            base_criterion if idem_criterion is None else idem_criterion
        )
        self.tight_criterion = (
            base_criterion if tight_criterion is None else tight_criterion
        )

        self.lrec_w = lrec_w
        self.lidem_w = lidem_w
        self.ltight_w = ltight_w
        self.tightness_loss_ratio_cap = tightness_loss_ratio_cap
        self.clamp_range: Optional[Tuple[float, float]] = None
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

        rec_raw = self.rec_criterion(fx, x)
        l_rec = self.lrec_w * rec_raw
        l_idem = self.lidem_w * self.idem_criterion(self.model_copy(fnoise), fnoise)
        if self.tight_criterion is self.rec_criterion:
            tight_rec_scale = rec_raw
        else:
            with torch.no_grad():
                tight_rec_scale = self.tight_criterion(fx, x)
        l_tight = -self.ltight_w * clamped_tightness_loss(
            self(fnoise_d),
            fnoise_d,
            rec_loss_raw=tight_rec_scale,
            clamp_ratio=self.tightness_loss_ratio_cap,
            criterion=self.tight_criterion,
        )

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
