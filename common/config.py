"""YAML-driven training configuration, validation, and in-place resume resolution."""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import torch
import yaml

from common.losses import VALID_CRITERIA
from common.training import IMMUTABLE_RESUME_KEYS, MUTABLE_RESUME_KEYS

VALID_CONDITIONING: Tuple[str, ...] = ("channel", "filter", "none")
VALID_MONITOR_MODES: Tuple[str, ...] = ("min", "max")

YAML_SECTION_FIELD_MAP: Dict[str, Dict[str, str]] = {
    "monitor": {
        "metric": "monitor_metric",
        "mode": "monitor_mode",
        "metric_every_n_epochs": "metric_every_n_epochs",
    },
    "model": {
        "conditioning": "conditioning",
        "latent_dim": "latent_dim",
        "intermediate_dim": "intermediate_dim",
        "embedding_dim": "embedding_dim",
        "dropout": "dropout",
    },
    "loss": {
        "criterion": "criterion",
        "ssim_weight": "ssim_weight",
        "ssim_sigma": "ssim_sigma",
        "lrec_w": "lrec_w",
        "lidem_noise_w": "lidem_noise_w",
        "ltight_noise_w": "ltight_noise_w",
        "lidem_mismatch_w": "lidem_mismatch_w",
        "ltight_mismatch_w": "ltight_mismatch_w",
        "tightness_loss_ratio_cap": "tightness_loss_ratio_cap",
        "num_mismatches": "num_mismatches",
    },
    "data": {
        "data_root": "data_root",
        "download": "download",
        "batch_size": "batch_size",
        "num_workers": "num_workers",
        "noise_std": "noise_std",
    },
    "training": {
        "learning_rate": "learning_rate",
        "num_epochs": "num_epochs",
        "precision": "precision",
        "out_dir": "out_dir",
    },
    "callbacks": {
        "sample_generation_every_n_epochs": "sample_generation_every_n_epochs",
    },
    "early_stopping": {
        "patience": "early_stopping_patience",
        "min_delta": "early_stopping_min_delta",
    },
}

TOP_LEVEL_KEYS: Tuple[str, ...] = ("seed",)


@dataclass
class TrainConfig:
    """Validated flat training configuration shared by MNIST and CIFAR-10 trainers."""

    seed: int = 0
    # Monitor
    monitor_metric: str = "val/loss"
    monitor_mode: str = "min"
    metric_every_n_epochs: int = 5
    # Model
    conditioning: str = "channel"
    latent_dim: int = 96
    intermediate_dim: int = 512
    embedding_dim: int = 32
    dropout: float = 0.15
    # Loss
    criterion: str = "l1"
    ssim_weight: float = 0.5
    ssim_sigma: float = 1.5
    lrec_w: float = 20.0
    lidem_noise_w: float = 20.0
    ltight_noise_w: float = 2.5
    lidem_mismatch_w: float = 3.0
    ltight_mismatch_w: float = 1.0
    tightness_loss_ratio_cap: Optional[float] = None
    num_mismatches: Optional[int] = None
    # Data
    data_root: str = "cifar10"
    download: bool = False
    batch_size: int = 128
    num_workers: int = 0
    noise_std: float = 0.0
    # Training
    learning_rate: float = 1e-4
    num_epochs: int = 100
    precision: str = "auto"
    out_dir: str = "."
    # Callbacks
    sample_generation_every_n_epochs: int = 5
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.0
    # Runtime resume pointer (not saved in run_config)
    resume: Optional[str] = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.monitor_metric:
            raise ValueError("monitor.metric must be a non-empty string.")
        if self.monitor_mode not in VALID_MONITOR_MODES:
            raise ValueError(
                f"monitor.mode must be one of {VALID_MONITOR_MODES}, got {self.monitor_mode!r}."
            )
        if self.metric_every_n_epochs < 0:
            raise ValueError(
                f"monitor.metric_every_n_epochs must be >= 0, got {self.metric_every_n_epochs}."
            )
        if self.conditioning not in VALID_CONDITIONING:
            raise ValueError(
                f"conditioning must be one of {VALID_CONDITIONING}, got {self.conditioning!r}."
            )
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be > 0, got {self.latent_dim}.")
        if self.intermediate_dim <= 0:
            raise ValueError(
                f"intermediate_dim must be > 0, got {self.intermediate_dim}."
            )
        if self.embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {self.embedding_dim}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")
        if self.criterion not in VALID_CRITERIA:
            raise ValueError(
                f"loss.criterion must be one of {VALID_CRITERIA}, got {self.criterion!r}."
            )
        if not (0.0 <= self.ssim_weight <= 1.0):
            raise ValueError(
                f"loss.ssim_weight must be in [0, 1], got {self.ssim_weight}."
            )
        if self.ssim_sigma <= 0.0:
            raise ValueError(
                f"loss.ssim_sigma must be > 0, got {self.ssim_sigma}."
            )
        if (
            self.tightness_loss_ratio_cap is not None
            and self.tightness_loss_ratio_cap <= 0.0
        ):
            raise ValueError(
                f"tightness_loss_ratio_cap must be > 0, got {self.tightness_loss_ratio_cap}."
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")
        if self.noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {self.noise_std}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be > 0, got {self.num_epochs}.")
        if self.sample_generation_every_n_epochs < 0:
            raise ValueError(
                "sample_generation_every_n_epochs must be >= 0, "
                f"got {self.sample_generation_every_n_epochs}."
            )
        if self.early_stopping_patience < 0:
            raise ValueError(
                f"early_stopping.patience must be >= 0, got {self.early_stopping_patience}."
            )
        if self.early_stopping_min_delta < 0.0:
            raise ValueError(
                f"early_stopping.min_delta must be >= 0, got {self.early_stopping_min_delta}."
            )

    def to_run_config(self) -> Dict[str, Any]:
        """Return serializable flat dictionary embedded into saved checkpoints."""
        data = asdict(self)
        return {
            key: data[key]
            for key in (*IMMUTABLE_RESUME_KEYS, *MUTABLE_RESUME_KEYS)
            if key in data
        }

    def to_nested_dict(self) -> Dict[str, Any]:
        """Return grouped YAML-friendly dictionary mirroring :data:`YAML_SECTION_FIELD_MAP`."""
        data = asdict(self)
        nested: Dict[str, Any] = {key: data[key] for key in TOP_LEVEL_KEYS}
        for section, key_map in YAML_SECTION_FIELD_MAP.items():
            nested[section] = {
                yaml_key: data[field_name]
                for yaml_key, field_name in key_map.items()
            }
        return nested


def default_cifar10_config() -> TrainConfig:
    """Return default training configuration for CIFAR-10 (32x32 RGB)."""
    return TrainConfig(
        seed=0,
        monitor_metric="val/loss",
        monitor_mode="min",
        metric_every_n_epochs=5,
        conditioning="channel",
        latent_dim=96,
        intermediate_dim=512,
        embedding_dim=32,
        dropout=0.15,
        criterion="l1",
        ssim_weight=0.5,
        ssim_sigma=1.5,
        lrec_w=20.0,
        lidem_noise_w=20.0,
        ltight_noise_w=2.5,
        lidem_mismatch_w=3.0,
        ltight_mismatch_w=1.0,
        tightness_loss_ratio_cap=None,
        num_mismatches=None,
        data_root="cifar10",
        download=False,
        batch_size=128,
        num_workers=0,
        noise_std=0.0,
        learning_rate=1e-4,
        num_epochs=100,
        precision="auto",
        out_dir=".",
        sample_generation_every_n_epochs=5,
        early_stopping_patience=5,
        early_stopping_min_delta=0.0,
    )


def default_mnist_config() -> TrainConfig:
    """Return default training configuration for MNIST (28x28 grayscale)."""
    return TrainConfig(
        seed=0,
        monitor_metric="val/loss",
        monitor_mode="min",
        metric_every_n_epochs=0,
        conditioning="channel",
        latent_dim=16,
        intermediate_dim=512,
        embedding_dim=10,
        dropout=0.15,
        criterion="l1",
        ssim_weight=0.5,
        ssim_sigma=1.5,
        lrec_w=20.0,
        lidem_noise_w=20.0,
        ltight_noise_w=2.5,
        lidem_mismatch_w=3.0,
        ltight_mismatch_w=1.0,
        tightness_loss_ratio_cap=None,
        num_mismatches=None,
        data_root="mnist",
        download=False,
        batch_size=256,
        num_workers=0,
        noise_std=0.15,
        learning_rate=1e-4,
        num_epochs=100,
        precision="auto",
        out_dir=".",
        sample_generation_every_n_epochs=5,
        early_stopping_patience=5,
        early_stopping_min_delta=0.0,
    )


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def load_yaml_overrides(yaml_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and strictly validate a grouped training YAML file into a flat dict."""
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config YAML file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Config YAML {path} must define a mapping at top level, got {type(raw).__name__}."
        )

    allowed_top = set(TOP_LEVEL_KEYS) | set(YAML_SECTION_FIELD_MAP.keys())
    unknown_top = sorted(set(raw.keys()) - allowed_top)
    if unknown_top:
        raise ValueError(
            f"Unknown top-level key(s) in {path}: {unknown_top}. "
            f"Allowed keys/sections: {sorted(allowed_top)}."
        )

    overrides: Dict[str, Any] = {}
    for key in TOP_LEVEL_KEYS:
        if key in raw:
            overrides[key] = raw[key]

    for section, key_map in YAML_SECTION_FIELD_MAP.items():
        if section not in raw or raw[section] is None:
            continue
        section_val = raw[section]
        if not isinstance(section_val, Mapping):
            raise ValueError(
                f"Section {section!r} in {path} must be a mapping, got {type(section_val).__name__}."
            )
        unknown_keys = sorted(set(section_val.keys()) - set(key_map.keys()))
        if unknown_keys:
            raise ValueError(
                f"Unknown key(s) in section {section!r} of {path}: {unknown_keys}. "
                f"Allowed keys: {list(key_map.keys())}."
            )
        if section == "monitor" and "metric" in section_val and "mode" not in section_val:
            raise ValueError(
                f"Section 'monitor' in {path} specifies 'metric' without 'mode'. "
                "Explicitly specify 'mode' ('min' or 'max')."
            )
        for yaml_key, value in section_val.items():
            overrides[key_map[yaml_key]] = value

    return overrides


def load_train_config(
    yaml_path: Union[str, Path],
    base_config: TrainConfig,
) -> TrainConfig:
    """Load a YAML config file merged on top of ``base_config``."""
    overrides = load_yaml_overrides(yaml_path)
    merged = asdict(base_config)
    merged.update(overrides)
    return TrainConfig(**merged)


def build_train_cli_parser(description: str) -> ArgumentParser:
    """Build the minimal YAML + resume CLI parser shared by MNIST and CIFAR-10."""
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help="Path to YAML training configuration file (required unless --resume is set)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (e.g. .../last.ckpt) to resume training in place",
    )
    parser.add_argument(
        "-e",
        "--num-epochs",
        type=int,
        default=None,
        help="Optional override for total training epochs (especially useful with --resume)",
    )
    return parser


def parse_train_cli(
    description: str,
    argv: Optional[Sequence[str]] = None,
) -> Namespace:
    """Parse minimal training CLI arguments."""
    return build_train_cli_parser(description).parse_args(argv)


def resolve_training_config(
    cli_args: Namespace,
    base_config: TrainConfig,
) -> Tuple[TrainConfig, bool]:
    """Resolve final :class:`TrainConfig` and ``lr_overridden`` from CLI + YAML + checkpoint.

    Rules:
    - Fresh run (no ``--resume``): ``--config`` is required; YAML fields merge onto
      ``base_config`` and optional ``-e/--num-epochs`` overrides ``num_epochs``.
    - Resumed run (``--resume`` set):
      - Any field omitted from ``--config`` (or if ``--config`` is omitted) inherits
        its value from ``ckpt["run_config"]``.
      - Any immutable field explicitly present in ``--config`` must match
        ``ckpt["run_config"]``, otherwise raises ``ValueError``.
      - Any mutable field explicitly present in ``--config`` (or ``-e``) overrides
        ``ckpt["run_config"]``.
      - ``out_dir`` is locked to ``Path(resume).resolve().parent.parent.parent``.
    """
    config_path = getattr(cli_args, "config", None)
    resume_path = getattr(cli_args, "resume", None)
    num_epochs_override = getattr(cli_args, "num_epochs", None)

    if not config_path and not resume_path:
        raise ValueError("Either --config or --resume must be provided.")

    explicit_overrides: Dict[str, Any] = (
        load_yaml_overrides(config_path) if config_path else {}
    )
    if num_epochs_override is not None:
        explicit_overrides["num_epochs"] = num_epochs_override

    if not resume_path:
        merged = asdict(base_config)
        merged.update(explicit_overrides)
        merged["resume"] = None
        return TrainConfig(**merged), False

    ckpt_path = Path(resume_path).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

    expected_base_dir = ckpt_path.parent.parent.parent
    mismatches: List[str] = []
    if (
        "out_dir" in explicit_overrides
        and Path(explicit_overrides["out_dir"]).resolve() != expected_base_dir
    ):
        mismatches.append(
            f"out_dir (checkpoint={expected_base_dir!s}, "
            f"config={Path(explicit_overrides['out_dir']).resolve()!s})"
        )

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    saved_config = ckpt.get("run_config")
    if saved_config is None:
        if mismatches:
            raise ValueError(
                "Cannot resume with conflicting immutable config field(s): "
                + "; ".join(mismatches)
            )
        if not config_path:
            raise ValueError(
                f"Legacy checkpoint {ckpt_path} has no saved run_config; "
                "pass --config <file.yaml> alongside --resume."
            )
        warnings.warn(
            f"Checkpoint {ckpt_path} has no saved run_config; using YAML config.",
            UserWarning,
            stacklevel=2,
        )
        merged = asdict(base_config)
        merged.update(explicit_overrides)
        merged["out_dir"] = str(expected_base_dir)
        merged["resume"] = str(ckpt_path)
        return TrainConfig(**merged), "learning_rate" in explicit_overrides

    for key in IMMUTABLE_RESUME_KEYS:
        if key not in saved_config:
            continue
        if key in explicit_overrides:
            if not _values_equal(explicit_overrides[key], saved_config[key]):
                mismatches.append(
                    f"{key} (checkpoint={saved_config[key]!r}, config={explicit_overrides[key]!r})"
                )

    if mismatches:
        raise ValueError(
            "Cannot resume with conflicting immutable config field(s): "
            + "; ".join(mismatches)
        )

    merged = asdict(base_config)
    for key in (*IMMUTABLE_RESUME_KEYS, *MUTABLE_RESUME_KEYS):
        if key in saved_config:
            merged[key] = saved_config[key]
    for key in MUTABLE_RESUME_KEYS:
        if key in explicit_overrides:
            merged[key] = explicit_overrides[key]

    merged["out_dir"] = str(expected_base_dir)
    merged["resume"] = str(ckpt_path)

    saved_lr = saved_config.get("learning_rate")
    lr_overridden = (
        "learning_rate" in explicit_overrides
        and saved_lr is not None
        and not _values_equal(explicit_overrides["learning_rate"], saved_lr)
    )
    return TrainConfig(**merged), lr_overridden
