"""YAML-driven training configuration, validation, and in-place resume resolution."""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import torch
import yaml

from common.losses import VALID_CRITERIA
from common.training import IMMUTABLE_RESUME_KEYS, MUTABLE_RESUME_KEYS

VALID_CONDITIONING: Tuple[str, ...] = ("channel", "filter", "none")
VALID_BACKBONES: Tuple[str, ...] = ("dcgan", "resnet")
VALID_MONITOR_MODES: Tuple[str, ...] = ("min", "max")

LOSS_TERM_KEYS: Tuple[str, ...] = ("weight", "criterion", "ssim_weight", "ssim_sigma")
TIGHTNESS_LOSS_TERM_KEYS: Tuple[str, ...] = (*LOSS_TERM_KEYS, "ratio_cap")
LOSS_TERM_FIELD_MAP: Dict[str, Tuple[str, bool]] = {
    "rec": ("rec_loss", False),
    "idem_noise": ("idem_noise_loss", False),
    "tight_noise": ("tight_noise_loss", True),
    "idem_mismatch": ("idem_mismatch_loss", False),
    "tight_mismatch": ("tight_mismatch_loss", True),
}
MISMATCH_LOSS_FIELDS: Tuple[str, ...] = (
    "idem_mismatch_loss",
    "tight_mismatch_loss",
    "num_mismatches",
)

YAML_SECTION_FIELD_MAP: Dict[str, Dict[str, str]] = {
    "monitor": {
        "metric": "monitor_metric",
        "mode": "monitor_mode",
        "metric_every_n_epochs": "metric_every_n_epochs",
    },
    "model": {
        "conditioning": "conditioning",
        "backbone": "backbone",
        "cond_channels": "cond_channels",
        "latent_dim": "latent_dim",
        "intermediate_dim": "intermediate_dim",
        "embedding_dim": "embedding_dim",
        "dropout": "dropout",
    },
    "loss": {
        "rec": "rec_loss",
        "idem_noise": "idem_noise_loss",
        "tight_noise": "tight_noise_loss",
        "idem_mismatch": "idem_mismatch_loss",
        "tight_mismatch": "tight_mismatch_loss",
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
class LossTermConfig:
    """Configuration for a single non-tightening loss summand."""

    weight: float = 1.0
    criterion: str = "l1"
    ssim_weight: float = 0.5
    ssim_sigma: float = 1.5

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, term_name: str = "loss") -> None:
        if self.weight < 0.0:
            raise ValueError(f"{term_name}.weight must be >= 0, got {self.weight}.")
        if self.criterion not in VALID_CRITERIA:
            raise ValueError(
                f"{term_name}.criterion must be one of {VALID_CRITERIA}, got {self.criterion!r}."
            )
        if not (0.0 <= self.ssim_weight <= 1.0):
            raise ValueError(
                f"{term_name}.ssim_weight must be in [0, 1], got {self.ssim_weight}."
            )
        if self.ssim_sigma <= 0.0:
            raise ValueError(
                f"{term_name}.ssim_sigma must be > 0, got {self.ssim_sigma}."
            )


@dataclass
class TightnessLossTermConfig(LossTermConfig):
    """Configuration for a tightening loss summand with optional ``ratio_cap``."""

    ratio_cap: Optional[float] = None

    def validate(self, term_name: str = "loss") -> None:
        super().validate(term_name=term_name)
        if self.ratio_cap is not None and self.ratio_cap <= 0.0:
            raise ValueError(
                f"{term_name}.ratio_cap must be > 0, got {self.ratio_cap}."
            )


def _coerce_loss_term(
    val: Any, is_tight: bool, allow_none: bool = False
) -> Optional[LossTermConfig]:
    if val is None:
        if allow_none:
            return None
        raise ValueError("Loss term configuration cannot be None.")
    cls = TightnessLossTermConfig if is_tight else LossTermConfig
    if isinstance(val, cls):
        return val
    if isinstance(val, LossTermConfig) and not is_tight:
        return val
    if isinstance(val, Mapping):
        return cls(**val)
    raise ValueError(
        f"Expected {cls.__name__} or mapping, got {type(val).__name__}."
    )


@dataclass
class TrainConfig:
    """Validated training configuration shared by MNIST and CIFAR-10 trainers."""

    seed: int = 0
    # Monitor
    monitor_metric: str = "val/loss"
    monitor_mode: str = "min"
    metric_every_n_epochs: int = 5
    # Model
    conditioning: str = "channel"
    backbone: str = "dcgan"
    cond_channels: int = 1
    latent_dim: int = 96
    intermediate_dim: int = 512
    embedding_dim: int = 32
    dropout: float = 0.15
    # Per-term Loss
    rec_loss: LossTermConfig = field(
        default_factory=lambda: LossTermConfig(weight=20.0)
    )
    idem_noise_loss: LossTermConfig = field(
        default_factory=lambda: LossTermConfig(weight=20.0)
    )
    tight_noise_loss: TightnessLossTermConfig = field(
        default_factory=lambda: TightnessLossTermConfig(weight=2.5)
    )
    idem_mismatch_loss: Optional[LossTermConfig] = None
    tight_mismatch_loss: Optional[TightnessLossTermConfig] = None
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
        self.rec_loss = _coerce_loss_term(self.rec_loss, is_tight=False)  # type: ignore[assignment]
        self.idem_noise_loss = _coerce_loss_term(self.idem_noise_loss, is_tight=False)  # type: ignore[assignment]
        self.tight_noise_loss = _coerce_loss_term(self.tight_noise_loss, is_tight=True)  # type: ignore[assignment]
        self.idem_mismatch_loss = _coerce_loss_term(
            self.idem_mismatch_loss, is_tight=False, allow_none=True
        )
        self.tight_mismatch_loss = _coerce_loss_term(  # type: ignore[assignment]
            self.tight_mismatch_loss, is_tight=True, allow_none=True
        )
        if self.conditioning != "none":
            if self.idem_mismatch_loss is None:
                self.idem_mismatch_loss = LossTermConfig(weight=3.0)
            if self.tight_mismatch_loss is None:
                self.tight_mismatch_loss = TightnessLossTermConfig(weight=1.0)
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
        if self.backbone not in VALID_BACKBONES:
            raise ValueError(
                f"model.backbone must be one of {VALID_BACKBONES}, got {self.backbone!r}."
            )
        if self.backbone == "resnet" and self.conditioning != "none":
            raise ValueError(
                "model.backbone='resnet' is currently only supported for Vanilla IGN (conditioning='none')."
            )
        if (
            isinstance(self.cond_channels, bool)
            or not isinstance(self.cond_channels, int)
            or self.cond_channels < 1
        ):
            raise ValueError(
                f"model.cond_channels must be an integer >= 1, got {self.cond_channels!r}."
            )
        if self.cond_channels != 1 and self.conditioning != "channel":
            raise ValueError(
                "model.cond_channels > 1 is only supported for channel conditioning "
                f"(conditioning='channel'), got conditioning={self.conditioning!r}."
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

        self.rec_loss.validate("loss.rec")
        self.idem_noise_loss.validate("loss.idem_noise")
        self.tight_noise_loss.validate("loss.tight_noise")

        if self.conditioning == "none":
            forbidden = [
                name
                for name, val in (
                    ("idem_mismatch", self.idem_mismatch_loss),
                    ("tight_mismatch", self.tight_mismatch_loss),
                    ("num_mismatches", self.num_mismatches),
                )
                if val is not None
            ]
            if forbidden:
                raise ValueError(
                    "Vanilla IGN (conditioning='none') configs must not specify "
                    f"mismatch loss field(s): {forbidden}."
                )
        else:
            if self.idem_mismatch_loss is None or self.tight_mismatch_loss is None:
                raise ValueError(
                    "Conditional CIGN configs must specify idem_mismatch and tight_mismatch losses."
                )
            self.idem_mismatch_loss.validate("loss.idem_mismatch")
            self.tight_mismatch_loss.validate("loss.tight_mismatch")
            if self.num_mismatches is not None and self.num_mismatches < 1:
                raise ValueError(
                    f"loss.num_mismatches must be >= 1 or None, got {self.num_mismatches}."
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
        """Return serializable dictionary embedded into saved checkpoints."""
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
            if section == "loss" and self.conditioning == "none":
                nested[section] = {
                    yaml_key: data[field_name]
                    for yaml_key, field_name in key_map.items()
                    if field_name not in MISMATCH_LOSS_FIELDS
                }
            else:
                nested[section] = {
                    yaml_key: data[field_name]
                    for yaml_key, field_name in key_map.items()
                }
        return nested


def default_cifar10_config(conditioning: str = "channel") -> TrainConfig:
    """Return default training configuration for CIFAR-10 (32x32 RGB)."""
    is_cond = conditioning != "none"
    return TrainConfig(
        seed=0,
        monitor_metric="val/loss",
        monitor_mode="min",
        metric_every_n_epochs=5,
        conditioning=conditioning,
        backbone="dcgan",
        cond_channels=1,
        latent_dim=96,
        intermediate_dim=512,
        embedding_dim=32,
        dropout=0.15,
        rec_loss=LossTermConfig(weight=20.0),
        idem_noise_loss=LossTermConfig(weight=20.0),
        tight_noise_loss=TightnessLossTermConfig(weight=2.5),
        idem_mismatch_loss=LossTermConfig(weight=3.0) if is_cond else None,
        tight_mismatch_loss=TightnessLossTermConfig(weight=1.0) if is_cond else None,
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


def default_mnist_config(conditioning: str = "channel") -> TrainConfig:
    """Return default training configuration for MNIST (28x28 grayscale)."""
    is_cond = conditioning != "none"
    return TrainConfig(
        seed=0,
        monitor_metric="val/loss",
        monitor_mode="min",
        metric_every_n_epochs=0,
        conditioning=conditioning,
        backbone="dcgan",
        cond_channels=1,
        latent_dim=16,
        intermediate_dim=512,
        embedding_dim=10,
        dropout=0.15,
        rec_loss=LossTermConfig(weight=20.0),
        idem_noise_loss=LossTermConfig(weight=20.0),
        tight_noise_loss=TightnessLossTermConfig(weight=2.5),
        idem_mismatch_loss=LossTermConfig(weight=3.0) if is_cond else None,
        tight_mismatch_loss=TightnessLossTermConfig(weight=1.0) if is_cond else None,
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
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _partial_mapping_matches(override: Mapping[str, Any], saved: Any) -> bool:
    """Return True iff every explicitly specified key in ``override`` matches ``saved``."""
    if not isinstance(saved, Mapping):
        return False
    for k, v in override.items():
        if k not in saved or not _values_equal(v, saved[k]):
            return False
    return True


def _upgrade_legacy_run_config(saved_config: Mapping[str, Any]) -> Dict[str, Any]:
    """Translate legacy flat-loss ``run_config`` dicts into the nested per-term schema."""
    upgraded = dict(saved_config)
    upgraded.setdefault("cond_channels", 1)
    if "rec_loss" in upgraded:
        return upgraded

    criterion = upgraded.get("criterion", "l1")
    ssim_weight = upgraded.get("ssim_weight", 0.5)
    ssim_sigma = upgraded.get("ssim_sigma", 1.5)
    ratio_cap = upgraded.get("tightness_loss_ratio_cap")
    conditioning = upgraded.get("conditioning", "channel")

    def _term(weight: float, is_tight: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "weight": float(weight),
            "criterion": criterion,
            "ssim_weight": float(ssim_weight),
            "ssim_sigma": float(ssim_sigma),
        }
        if is_tight:
            d["ratio_cap"] = ratio_cap
        return d

    upgraded["rec_loss"] = _term(upgraded.get("lrec_w", 20.0))
    upgraded["idem_noise_loss"] = _term(upgraded.get("lidem_noise_w", 20.0))
    upgraded["tight_noise_loss"] = _term(
        upgraded.get("ltight_noise_w", 2.5), is_tight=True
    )
    if conditioning == "none":
        upgraded["idem_mismatch_loss"] = None
        upgraded["tight_mismatch_loss"] = None
        upgraded["num_mismatches"] = None
    else:
        upgraded["idem_mismatch_loss"] = _term(upgraded.get("lidem_mismatch_w", 3.0))
        upgraded["tight_mismatch_loss"] = _term(
            upgraded.get("ltight_mismatch_w", 1.0), is_tight=True
        )
    return upgraded


def load_yaml_overrides(yaml_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and strictly validate a grouped training YAML file into an override dict."""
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
        if section == "loss":
            for yaml_key, value in section_val.items():
                if yaml_key == "num_mismatches":
                    overrides["num_mismatches"] = value
                    continue
                field_name, is_tight = LOSS_TERM_FIELD_MAP[yaml_key]
                if not isinstance(value, Mapping):
                    raise ValueError(
                        f"Section 'loss.{yaml_key}' in {path} must be a mapping, "
                        f"got {type(value).__name__}."
                    )
                allowed_term_keys = (
                    TIGHTNESS_LOSS_TERM_KEYS if is_tight else LOSS_TERM_KEYS
                )
                bad_term_keys = sorted(set(value.keys()) - set(allowed_term_keys))
                if bad_term_keys:
                    raise ValueError(
                        f"Unknown key(s) in 'loss.{yaml_key}' of {path}: {bad_term_keys}. "
                        f"Allowed keys: {list(allowed_term_keys)}."
                    )
                overrides[field_name] = dict(value)
        else:
            for yaml_key, value in section_val.items():
                overrides[key_map[yaml_key]] = value

    return overrides


def _merge_config_with_overrides(
    base_config: TrainConfig,
    overrides: Mapping[str, Any],
) -> Dict[str, Any]:
    """Merge YAML override dict onto ``base_config`` with strict Vanilla IGN validation."""
    merged = asdict(base_config)
    target_conditioning = overrides.get("conditioning", base_config.conditioning)

    if target_conditioning == "none":
        forbidden = [
            key for key in MISMATCH_LOSS_FIELDS if key in overrides
        ]
        if forbidden:
            raise ValueError(
                "Vanilla IGN (conditioning='none') configs must not specify "
                f"mismatch loss field(s): {forbidden}."
            )
        merged["idem_mismatch_loss"] = None
        merged["tight_mismatch_loss"] = None
        merged["num_mismatches"] = None
    else:
        if merged["idem_mismatch_loss"] is None:
            merged["idem_mismatch_loss"] = asdict(LossTermConfig(weight=3.0))
        if merged["tight_mismatch_loss"] is None:
            merged["tight_mismatch_loss"] = asdict(TightnessLossTermConfig(weight=1.0))

    loss_term_fields = {field_name for field_name, _ in LOSS_TERM_FIELD_MAP.values()}
    for key, value in overrides.items():
        if key in loss_term_fields and isinstance(value, Mapping):
            base_term = merged.get(key)
            if isinstance(base_term, Mapping):
                merged[key] = {**base_term, **value}
            else:
                merged[key] = dict(value)
        else:
            merged[key] = value
    return merged


def load_train_config(
    yaml_path: Union[str, Path],
    base_config: TrainConfig,
) -> TrainConfig:
    """Load a YAML config file merged on top of ``base_config``."""
    overrides = load_yaml_overrides(yaml_path)
    merged = _merge_config_with_overrides(base_config, overrides)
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
    """Resolve final :class:`TrainConfig` and ``lr_overridden`` from CLI + YAML + checkpoint."""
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
        merged = _merge_config_with_overrides(base_config, explicit_overrides)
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
    raw_saved_config = ckpt.get("run_config")
    if raw_saved_config is None:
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
        merged = _merge_config_with_overrides(base_config, explicit_overrides)
        merged["out_dir"] = str(expected_base_dir)
        merged["resume"] = str(ckpt_path)
        return TrainConfig(**merged), "learning_rate" in explicit_overrides

    saved_config = _upgrade_legacy_run_config(raw_saved_config)
    saved_conditioning = saved_config.get("conditioning", base_config.conditioning)
    if saved_conditioning == "none":
        forbidden = [
            key for key in MISMATCH_LOSS_FIELDS if key in explicit_overrides
        ]
        if forbidden:
            raise ValueError(
                "Vanilla IGN (conditioning='none') configs must not specify "
                f"mismatch loss field(s): {forbidden}."
            )

    loss_term_fields = {field_name for field_name, _ in LOSS_TERM_FIELD_MAP.values()}
    for key in IMMUTABLE_RESUME_KEYS:
        if key not in saved_config:
            continue
        if key in explicit_overrides:
            override_val = explicit_overrides[key]
            saved_val = saved_config[key]
            if key in loss_term_fields and isinstance(override_val, Mapping):
                if not _partial_mapping_matches(override_val, saved_val):
                    mismatches.append(
                        f"{key} (checkpoint={saved_val!r}, config={override_val!r})"
                    )
            elif not _values_equal(override_val, saved_val):
                mismatches.append(
                    f"{key} (checkpoint={saved_val!r}, config={override_val!r})"
                )

    if mismatches:
        raise ValueError(
            "Cannot resume with conflicting immutable config field(s): "
            + "; ".join(mismatches)
        )

    merged = asdict(base_config)
    if saved_conditioning == "none":
        merged["idem_mismatch_loss"] = None
        merged["tight_mismatch_loss"] = None
        merged["num_mismatches"] = None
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
