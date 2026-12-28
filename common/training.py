"""Shared training utilities for CIGN and vanilla IGN Lightning modules."""

import argparse
import math
from pathlib import Path
from time import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import warnings

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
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
    else:
        per_sample = criterion(pred, target)

    scale = rec_loss_raw.detach().clamp_min(eps) * clamp_ratio
    return (torch.tanh(per_sample / scale) * scale).mean()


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
    best_cb = ModelCheckpoint(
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

        if metrics:
            scalar_metrics = {name: float(val) for name, val in metrics.items()}
            pl_module.log_dict(
                scalar_metrics,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
                sync_dist=False,
            )


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def parse_args_with_explicit(
    parser: argparse.ArgumentParser,
    argv: Optional[Sequence[str]] = None,
) -> Tuple[argparse.Namespace, Set[str]]:
    """Parse CLI arguments and return ``(namespace, explicitly_passed_dest_names)``."""
    args = parser.parse_args(argv)
    saved_defaults = {
        action: action.default
        for action in parser._actions
        if action.dest != "help"
    }
    try:
        for action in saved_defaults:
            action.default = argparse.SUPPRESS
        explicit_ns = parser.parse_args(argv)
        explicit_keys = set(vars(explicit_ns).keys())
    finally:
        for action, default in saved_defaults.items():
            action.default = default
    return args, explicit_keys


def extract_run_config(
    args: argparse.Namespace,
    immutable_keys: Iterable[str] = IMMUTABLE_RESUME_KEYS,
    mutable_keys: Iterable[str] = MUTABLE_RESUME_KEYS,
) -> Dict[str, Any]:
    """Extract serializable run configuration keys from parsed CLI ``args``."""
    config: Dict[str, Any] = {}
    for key in (*immutable_keys, *mutable_keys):
        if hasattr(args, key):
            config[key] = getattr(args, key)
    return config


def resolve_resume_args(
    args: argparse.Namespace,
    explicit_keys: Set[str],
    immutable_keys: Iterable[str] = IMMUTABLE_RESUME_KEYS,
    mutable_keys: Iterable[str] = MUTABLE_RESUME_KEYS,
) -> Tuple[argparse.Namespace, bool]:
    """Validate and merge checkpoint ``run_config`` into ``args`` when resuming.

    Rules when ``args.resume`` is provided:
    - Any omitted CLI flag inherits the value stored in ``ckpt["run_config"]``
      (never falling back to CLI defaults).
    - Any explicitly passed immutable flag must match ``ckpt["run_config"]``;
      otherwise raises ``ValueError`` listing every conflicting flag.
    - Any explicitly passed mutable flag overrides ``ckpt["run_config"]``.
    - ``out_dir`` is locked to the checkpoint's base directory
      (``Path(args.resume).resolve().parent.parent.parent``).

    Returns:
        Tuple ``(resolved_args, lr_overridden)`` where ``lr_overridden`` is
        ``True`` if ``learning_rate`` was explicitly changed relative to the
        checkpoint's saved learning rate.
    """
    if not getattr(args, "resume", None):
        return args, False

    ckpt_path = Path(args.resume).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

    expected_base_dir = ckpt_path.parent.parent.parent
    mismatches: List[str] = []
    if "out_dir" in explicit_keys and Path(args.out_dir).resolve() != expected_base_dir:
        mismatches.append(
            f"out_dir (checkpoint={expected_base_dir!s}, cli={Path(args.out_dir).resolve()!s})"
        )

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    saved_config = ckpt.get("run_config")
    if saved_config is None:
        if mismatches:
            raise ValueError(
                "Cannot resume with conflicting immutable argument(s): "
                + "; ".join(mismatches)
            )
        warnings.warn(
            f"Checkpoint {ckpt_path} has no saved run_config; falling back to CLI arguments.",
            UserWarning,
            stacklevel=2,
        )
        args.out_dir = str(expected_base_dir)
        return args, "learning_rate" in explicit_keys

    for key in immutable_keys:
        if key not in saved_config or not hasattr(args, key):
            continue
        if key in explicit_keys:
            cli_val = getattr(args, key)
            ckpt_val = saved_config[key]
            if not _values_equal(cli_val, ckpt_val):
                mismatches.append(f"{key} (checkpoint={ckpt_val!r}, cli={cli_val!r})")
        else:
            setattr(args, key, saved_config[key])

    if mismatches:
        raise ValueError(
            "Cannot resume with conflicting immutable argument(s): "
            + "; ".join(mismatches)
        )

    saved_lr = saved_config.get("learning_rate")
    for key in mutable_keys:
        if key not in saved_config or not hasattr(args, key):
            continue
        if key not in explicit_keys:
            setattr(args, key, saved_config[key])

    args.out_dir = str(expected_base_dir)
    lr_overridden = (
        "learning_rate" in explicit_keys
        and saved_lr is not None
        and not _values_equal(args.learning_rate, saved_lr)
    )
    return args, lr_overridden


def resolve_run_dirs(
    args: argparse.Namespace,
    logging_timestamp: Optional[int] = None,
) -> Tuple[Path, Path, str, Optional[int]]:
    """Resolve ``(ckpt_dir, log_dir, run_name, tb_version)`` for fresh or resumed runs.

    On ``--resume``, reuses ``Path(args.resume).resolve().parent`` directly as
    ``ckpt_dir`` so PyTorch Lightning reloads ``ModelCheckpoint.best_model_score``
    and appends TensorBoard scalars to ``version=0`` in the matching run folder.
    """
    is_conditional = args.conditioning != "none"
    ckpt_group = (
        f"checkpoints_with_{args.conditioning}_conditioning"
        if is_conditional
        else "checkpoints_vanilla_ign"
    )
    log_group = f"{args.conditioning}_conditioning" if is_conditional else "vanilla_ign"

    if getattr(args, "resume", None):
        ckpt_dir = Path(args.resume).resolve().parent
        run_id = ckpt_dir.name
        base_dir = ckpt_dir.parent.parent
        log_dir = base_dir / log_group / run_id
        tb_version: Optional[int] = 0
    else:
        run_id = str(int(time()) if logging_timestamp is None else logging_timestamp)
        base_dir = Path(args.out_dir)
        ckpt_dir = base_dir / ckpt_group / run_id
        log_dir = base_dir / log_group / run_id
        tb_version = None

    run_name = (
        f"CIGN_with_{args.conditioning}_conditioning_{run_id}"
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
