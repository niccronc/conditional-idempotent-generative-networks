"""Shared training utilities for CIGN and vanilla IGN Lightning modules."""

from pathlib import Path
from time import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping as LightningEarlyStopping,
    ModelCheckpoint,
)
import torch
import torch.nn as nn

IMMUTABLE_RESUME_KEYS: Tuple[str, ...] = (
    "conditioning",
    "latent_dim",
    "intermediate_dim",
    "embedding_dim",
    "dropout",
    "noise_std",
    "seed",
    "lrec_w",
    "lidem_noise_w",
    "ltight_noise_w",
    "lidem_mismatch_w",
    "ltight_mismatch_w",
    "tightness_loss_ratio_cap",
    "num_mismatches",
    "criterion",
    "ssim_weight",
    "ssim_sigma",
    "monitor_metric",
    "monitor_mode",
)

MUTABLE_RESUME_KEYS: Tuple[str, ...] = (
    "learning_rate",
    "batch_size",
    "num_epochs",
    "num_workers",
    "data_root",
    "download",
    "precision",
    "sample_generation_every_n_epochs",
    "metric_every_n_epochs",
    "early_stopping_patience",
    "early_stopping_min_delta",
)


def resolve_precision(precision: Optional[str] = "auto") -> str:
    """Resolve Trainer precision string (defaults to ``16-mixed`` on CUDA)."""
    if precision is None or precision == "auto":
        return "16-mixed" if torch.cuda.is_available() else "32-true"
    return precision


def freeze_model(model: nn.Module) -> nn.Module:
    """Disable gradient tracking on all parameters of ``model`` in-place."""
    for param in model.parameters():
        param.requires_grad_(False)
    return model


@torch.no_grad()
def sync_frozen_model(src: nn.Module, dst: nn.Module) -> None:
    """Copy parameters and buffers from ``src`` into ``dst`` in-place.

    Avoids the Python dictionary allocation and key-validation overhead of
    ``dst.load_state_dict(src.state_dict())`` on every optimization step while
    keeping ``dst`` parameters frozen (``requires_grad=False``).
    """
    for p_dst, p_src in zip(dst.parameters(), src.parameters()):
        p_dst.copy_(p_src)
    for b_dst, b_src in zip(dst.buffers(), src.buffers()):
        b_dst.copy_(b_src)


def sample_prior(
    shape: Sequence[int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    clamp_range: Optional[Tuple[float, float]] = None,
) -> torch.Tensor:
    """Sample standard Gaussian noise ``N(0, I)`` directly on ``device``.

    Args:
        shape: Output tensor shape, e.g. ``(B, C, H, W)``.
        device: Target device.
        dtype: Target floating-point dtype.
        clamp_range: Optional ``(min, max)`` tuple to clamp sampled noise
            (defaults to ``None``, i.e. unclamped ``N(0, 1)``).

    Returns:
        Sampled noise tensor of shape ``shape`` on ``device``.
    """
    z = torch.randn(tuple(shape), device=device, dtype=dtype)
    if clamp_range is not None:
        z = z.clamp(min=clamp_range[0], max=clamp_range[1])
    return z


def create_mismatched_pairs(
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    num_classes: int = 10,
    num_mismatches: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create mismatched ``(x, y_hat)`` pairs with ``y_hat != y`` directly on device.

    Args:
        batch_x: Input batch of shape ``(B, ...)``.
        batch_y: True integer labels of shape ``(B,)`` in ``[0, num_classes - 1]``.
        num_classes: Total number of discrete classes ``K >= 2``.
        num_mismatches: Number of distinct mismatched labels ``m`` per sample.
            Defaults to ``num_classes - 1`` (all other labels, matching the
            original 1:1:(K-1) batch ratio). Passing a smaller ``m`` (e.g. 1 or 2)
            samples ``m`` distinct non-matching labels uniformly without replacement.

    Returns:
        Tuple ``(x_mismatched, y_mismatched)`` of shapes ``(m * B, ...)`` and ``(m * B,)``.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    m = num_classes - 1 if num_mismatches is None else num_mismatches
    if not (1 <= m <= num_classes - 1):
        raise ValueError(
            f"num_mismatches must be in [1, {num_classes - 1}], got {m}."
        )

    batch_size = batch_x.size(0)
    device = batch_x.device
    labels = batch_y.to(device=device, dtype=torch.long)

    x_new = batch_x.repeat_interleave(m, dim=0)

    if m == num_classes - 1:
        offsets = torch.arange(1, num_classes, device=device, dtype=torch.long)
        y_new = ((labels.unsqueeze(1) + offsets.unsqueeze(0)) % num_classes).reshape(-1)
    elif m == 1:
        offsets = torch.randint(1, num_classes, (batch_size,), device=device, dtype=torch.long)
        y_new = (labels + offsets) % num_classes
    else:
        scores = torch.rand((batch_size, num_classes - 1), device=device)
        offsets = scores.topk(m, dim=1).indices + 1
        y_new = ((labels.unsqueeze(1) + offsets) % num_classes).reshape(-1)

    return x_new, y_new


def clamped_tightness_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    rec_loss_raw: torch.Tensor,
    clamp_ratio: Optional[float],
    criterion: nn.Module,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute positive tightening distance, optionally tanh-clamped per sample.

    Implements Shocher et al. (ICLR 2024) tightness clamping:
        d_tilde_i = tanh(d_i / s) * s,   s = a * max(sg(L_rec_raw), eps)
    where ``d_i`` is the per-sample distance between ``pred`` and ``target`` and
    ``rec_loss_raw`` is the unweighted reconstruction loss (detached so tightening
    gradients never push reconstruction error upward).

    When ``clamp_ratio is None``, returns ``criterion(pred, target)`` unchanged.
    """
    if clamp_ratio is None:
        return criterion(pred, target)
    if clamp_ratio <= 0.0:
        raise ValueError(
            f"tightness_loss_ratio_cap must be > 0, got {clamp_ratio}."
        )

    if isinstance(criterion, nn.L1Loss):
        per_sample = (pred - target).abs().flatten(1).mean(dim=1)
    elif isinstance(criterion, nn.MSELoss):
        per_sample = (pred - target).pow(2).flatten(1).mean(dim=1)
    elif hasattr(criterion, "per_sample"):
        per_sample = criterion.per_sample(pred, target)
    else:
        per_sample = criterion(pred, target)

    scale = rec_loss_raw.detach().clamp_min(eps) * clamp_ratio
    return (torch.tanh(per_sample / scale) * scale).mean()


def _metric_ready_for_epoch(trainer: pl.Trainer, monitor: str) -> bool:
    """Return True iff ``monitor`` should be evaluated on ``trainer.current_epoch``.

    - If an active :class:`MetricCallback` owns ``monitor`` (has logged it), returns
      ``True`` strictly on epochs where that callback freshly logged it, preventing
      stale ``callback_metrics`` values from triggering checks on intermediate epochs.
    - Before any active :class:`MetricCallback` has run its first evaluation, waits
      quietly if ``monitor`` is not yet in ``trainer.callback_metrics``.
    - Otherwise (per-epoch validation metrics like ``val/loss``, or a misspelled key
      after all active metric callbacks have run at least once), returns ``True`` so
      Lightning evaluates it or raises its standard missing-metric error.
    """
    metric_callbacks = [
        cb
        for cb in trainer.callbacks
        if isinstance(cb, MetricCallback) and cb.every_n_epochs > 0
    ]

    for cb in metric_callbacks:
        if monitor in cb.last_logged_keys:
            return cb.last_logged_epoch == trainer.current_epoch

    if monitor in trainer.callback_metrics:
        return True

    if any(cb.last_logged_epoch is None for cb in metric_callbacks):
        return False

    return True


class _MetricAwareModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that aligns checks with periodic :class:`MetricCallback` keys."""

    def _save_topk_checkpoint(
        self, trainer: pl.Trainer, monitor_candidates: Dict[str, torch.Tensor]
    ) -> None:
        if self.monitor is not None and not _metric_ready_for_epoch(
            trainer, self.monitor
        ):
            return
        super()._save_topk_checkpoint(trainer, monitor_candidates)


class EarlyStopping(LightningEarlyStopping):
    """EarlyStopping that aligns checks with periodic :class:`MetricCallback` cadences.

    ``patience`` counts consecutive recorded evaluations of ``monitor`` without
    at least ``min_delta`` improvement (ignoring intermediate epochs where a
    periodic metric callback did not run). On ``--resume``, preserves the newly
    configured ``patience`` rather than letting Lightning's ``load_state_dict``
    overwrite it with the checkpoint's old patience value.
    """

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        configured_patience = self.patience
        super().load_state_dict(state_dict)
        self.patience = configured_patience

    def _should_skip_check(self, trainer: pl.Trainer) -> bool:
        if super()._should_skip_check(trainer):
            return True
        return not _metric_ready_for_epoch(trainer, self.monitor)


def build_early_stopping_callback(
    monitor: str,
    mode: str,
    patience: int = 5,
    min_delta: float = 0.0,
) -> Optional[EarlyStopping]:
    """Build an :class:`EarlyStopping` callback requiring explicit ``monitor`` and ``mode``.

    Returns ``None`` when ``patience == 0``.
    """
    if not monitor:
        raise ValueError("monitor must be a non-empty metric name.")
    if mode not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}.")
    if patience < 0:
        raise ValueError(f"patience must be >= 0, got {patience}.")
    if min_delta < 0.0:
        raise ValueError(f"min_delta must be >= 0, got {min_delta}.")
    if patience == 0:
        return None
    return EarlyStopping(
        monitor=monitor,
        mode=mode,
        patience=patience,
        min_delta=min_delta,
        verbose=True,
    )


def build_checkpoint_callbacks(
    ckpt_dir: Union[str, Path],
    monitor: str = "val/loss",
    mode: str = "min",
    every_n_epochs: int = 1,
    last_every_n_epochs: int = 1,
) -> List[ModelCheckpoint]:
    """Build independent ``best.ckpt`` and unconditional ``last.ckpt`` callbacks.

    Uses two separate ``ModelCheckpoint`` instances with ``save_last=False`` and
    ``enable_version_counter=False`` so ``last.ckpt`` is overwritten every
    ``last_every_n_epochs`` even when ``monitor`` stops improving (avoiding
    PyTorch Lightning's ``_save_last_checkpoint`` guard that skips ``last.ckpt``
    whenever no top-k save occurred on that step).
    """
    ckpt_dir_str = str(ckpt_dir)
    best_cb = _MetricAwareModelCheckpoint(
        monitor=monitor,
        mode=mode,
        dirpath=ckpt_dir_str,
        filename="best",
        save_top_k=1,
        save_last=False,
        enable_version_counter=False,
        every_n_epochs=every_n_epochs,
        verbose=True,
    )
    last_cb = ModelCheckpoint(
        monitor=None,
        dirpath=ckpt_dir_str,
        filename="last",
        save_top_k=1,
        save_last=False,
        enable_version_counter=False,
        every_n_epochs=last_every_n_epochs,
        verbose=False,
    )
    return [best_cb, last_cb]


class MetricCallback(pl.Callback):
    """Generic Lightning callback evaluating any callable metric every ``N`` epochs.

    Runs in ``on_train_epoch_end`` (independent of per-epoch validation loss)
    and logs every returned ``{metric_name: float}`` entry via
    ``pl_module.log_dict`` so metrics appear in TensorBoard and
    ``trainer.callback_metrics`` on the evaluated epoch.
    """

    def __init__(
        self,
        metric_fn: Callable[[pl.Trainer, pl.LightningModule], Mapping[str, float]],
        every_n_epochs: int = 5,
        run_in_eval_mode: bool = True,
    ):
        super().__init__()
        if every_n_epochs < 0:
            raise ValueError(
                f"every_n_epochs must be >= 0, got {every_n_epochs}."
            )
        self.metric_fn = metric_fn
        self.every_n_epochs = every_n_epochs
        self.run_in_eval_mode = run_in_eval_mode
        self.last_logged_keys: Set[str] = set()
        self.last_logged_epoch: Optional[int] = None

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if self.every_n_epochs <= 0:
            return
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        epoch_num = trainer.current_epoch + 1
        if epoch_num % self.every_n_epochs != 0:
            return

        was_training = pl_module.training
        if self.run_in_eval_mode:
            pl_module.eval()
        try:
            with torch.no_grad():
                metrics = self.metric_fn(trainer, pl_module)
        finally:
            if self.run_in_eval_mode and was_training:
                pl_module.train()

        self.last_logged_epoch = trainer.current_epoch
        if metrics:
            scalar_metrics = {name: float(val) for name, val in metrics.items()}
            self.last_logged_keys = set(scalar_metrics.keys())
            pl_module.log_dict(
                scalar_metrics,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=False,
            )


def resolve_run_dirs(
    config: Any,
    logging_timestamp: Optional[int] = None,
) -> Tuple[Path, Path, str, Optional[int]]:
    """Resolve ``(ckpt_dir, log_dir, run_name, tb_version)`` for fresh or resumed runs.

    On ``--resume``, reuses ``Path(config.resume).resolve().parent`` directly as
    ``ckpt_dir`` so PyTorch Lightning reloads ``ModelCheckpoint.best_model_score``
    and appends TensorBoard scalars to ``version=0`` in the matching run folder.
    """
    is_conditional = config.conditioning != "none"
    ckpt_group = (
        f"checkpoints_with_{config.conditioning}_conditioning"
        if is_conditional
        else "checkpoints_vanilla_ign"
    )
    log_group = f"{config.conditioning}_conditioning" if is_conditional else "vanilla_ign"

    if getattr(config, "resume", None):
        ckpt_dir = Path(config.resume).resolve().parent
        run_id = ckpt_dir.name
        base_dir = ckpt_dir.parent.parent
        log_dir = base_dir / log_group / run_id
        tb_version: Optional[int] = 0
    else:
        run_id = str(int(time()) if logging_timestamp is None else logging_timestamp)
        base_dir = Path(config.out_dir)
        ckpt_dir = base_dir / ckpt_group / run_id
        log_dir = base_dir / log_group / run_id
        tb_version = None

    run_name = (
        f"CIGN_with_{config.conditioning}_conditioning_{run_id}"
        if is_conditional
        else f"IGN_vanilla_{run_id}"
    )
    return ckpt_dir, log_dir, run_name, tb_version


class RunConfigCallback(pl.Callback):
    """Embed ``run_config`` into checkpoints and apply explicit LR overrides on resume."""

    def __init__(
        self,
        run_config: Mapping[str, Any],
        override_lr: Optional[float] = None,
    ):
        super().__init__()
        self.run_config = dict(run_config)
        self.override_lr = override_lr

    def on_save_checkpoint(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        checkpoint: Dict[str, Any],
    ) -> None:
        checkpoint["run_config"] = dict(self.run_config)

    def on_train_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if self.override_lr is None:
            return
        if hasattr(pl_module, "lr"):
            pl_module.lr = self.override_lr
        for optimizer in trainer.optimizers:
            for param_group in optimizer.param_groups:
                param_group["lr"] = self.override_lr
