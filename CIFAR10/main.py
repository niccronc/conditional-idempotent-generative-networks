"""YAML-driven training entry point for Vanilla IGN and CIGN on CIFAR-10 (32x32 RGB)."""

from time import time
from typing import Optional, Sequence

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
import torch

from CIFAR10.CIGN_channel.model_with_channel_conditioning import (
    CIGNWithChannelConditioning,
)
from CIFAR10.CIGN_filter.model_with_filter_conditioning import (
    CIGNWithFilterConditioning,
)
from CIFAR10.IGN_vanilla.model import VanillaIGN
from CIFAR10.IGN_vanilla.resnet import ResNetVanillaIGN
from CIFAR10.data import create_cifar10_dataloaders
from common.config import (
    TrainConfig,
    build_train_cli_parser,
    default_cifar10_config,
    resolve_training_config,
)
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.losses import build_criterion
from common.metrics import MultiScaleFIDMetric
from common.training import (
    MetricCallback,
    RunConfigCallback,
    build_checkpoint_callbacks,
    build_early_stopping_callback,
    resolve_precision,
    resolve_run_dirs,
)
from common.visualization import SampleGridCallback

CIFAR10_IMAGE_SHAPE = (3, 32, 32)
CIFAR10_NUM_CLASSES = 10
CIFAR10_FID_DIMS = (64, 192, 768, 2048)
CIFAR10_FID_SAMPLES_PER_CLASS = 250


def build_cli_parser():
    return build_train_cli_parser(
        description="Train Vanilla IGN or CIGN on CIFAR-10 (32x32 RGB) from a YAML config"
    )


def load_data(config: TrainConfig):
    return create_cifar10_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        download=config.download,
        data_root=config.data_root,
        noise_std=config.noise_std,
        horizontal_flip=True,
    )


def _criterion_from_term(term):
    return build_criterion(
        criterion=term.criterion,
        ssim_weight=term.ssim_weight,
        ssim_sigma=term.ssim_sigma,
    )


def initialize_model(config: TrainConfig):
    rec_criterion = _criterion_from_term(config.rec_loss)
    idem_noise_criterion = _criterion_from_term(config.idem_noise_loss)
    tight_noise_criterion = _criterion_from_term(config.tight_noise_loss)

    if config.conditioning == "none":
        net_cls = ResNetVanillaIGN if config.backbone == "resnet" else VanillaIGN
        net = net_cls(
            data_channels=CIFAR10_IMAGE_SHAPE[0],
            latent_dim=config.latent_dim,
            intermediate_dim=config.intermediate_dim,
            dropout_prob=config.dropout,
        )
        return VanillaIdempotentNetwork(
            model=net,
            lr=config.learning_rate,
            rec_criterion=rec_criterion,
            idem_criterion=idem_noise_criterion,
            tight_criterion=tight_noise_criterion,
            lrec_w=config.rec_loss.weight,
            lidem_w=config.idem_noise_loss.weight,
            ltight_w=config.tight_noise_loss.weight,
            image_shape=CIFAR10_IMAGE_SHAPE,
            tightness_loss_ratio_cap=config.tight_noise_loss.ratio_cap,
        )

    assert config.idem_mismatch_loss is not None
    assert config.tight_mismatch_loss is not None
    idem_mismatch_criterion = _criterion_from_term(config.idem_mismatch_loss)
    tight_mismatch_criterion = _criterion_from_term(config.tight_mismatch_loss)

    prior = torch.distributions.Normal(
        torch.zeros(*CIFAR10_IMAGE_SHAPE),
        torch.ones(*CIFAR10_IMAGE_SHAPE),
    )
    if config.conditioning == "filter":
        net = CIGNWithFilterConditioning(
            data_channels=CIFAR10_IMAGE_SHAPE[0],
            latent_dim=config.latent_dim,
            intermediate_dim=config.intermediate_dim,
            embedding_dim=config.embedding_dim,
            dropout_prob=config.dropout,
            num_classes=CIFAR10_NUM_CLASSES,
        )
    else:
        net = CIGNWithChannelConditioning(
            data_channels=CIFAR10_IMAGE_SHAPE[0],
            latent_dim=config.latent_dim,
            intermediate_dim=config.intermediate_dim,
            embedding_dim=config.embedding_dim,
            dropout_prob=config.dropout,
            num_classes=CIFAR10_NUM_CLASSES,
            cond_channels=config.cond_channels,
        )
    return IdempotentNetworkWithConditioning(
        prior=prior,
        model=net,
        lr=config.learning_rate,
        rec_criterion=rec_criterion,
        idem_noise_criterion=idem_noise_criterion,
        tight_noise_criterion=tight_noise_criterion,
        idem_mismatch_criterion=idem_mismatch_criterion,
        tight_mismatch_criterion=tight_mismatch_criterion,
        lrec_w=config.rec_loss.weight,
        lidem_noise_w=config.idem_noise_loss.weight,
        ltight_noise_w=config.tight_noise_loss.weight,
        lidem_mismatch_w=config.idem_mismatch_loss.weight,
        ltight_mismatch_w=config.tight_mismatch_loss.weight,
        num_classes=CIFAR10_NUM_CLASSES,
        num_mismatches=config.num_mismatches,
        image_shape=CIFAR10_IMAGE_SHAPE,
        tightness_loss_ratio_cap_noise=config.tight_noise_loss.ratio_cap,
        tightness_loss_ratio_cap_mismatch=config.tight_mismatch_loss.ratio_cap,
    )


def build_trainer(
    config: TrainConfig,
    logging_timestamp: Optional[int] = None,
    lr_overridden: bool = False,
) -> Trainer:
    is_conditional = config.conditioning != "none"
    ckpt_dir, log_dir, run_name, tb_version = resolve_run_dirs(
        config, logging_timestamp=logging_timestamp
    )

    callbacks = build_checkpoint_callbacks(
        ckpt_dir=ckpt_dir,
        monitor=config.monitor_metric,
        mode=config.monitor_mode,
    )
    callbacks.append(
        RunConfigCallback(
            run_config=config.to_run_config(),
            override_lr=config.learning_rate if lr_overridden else None,
        )
    )

    early_stopping_cb = build_early_stopping_callback(
        monitor=config.monitor_metric,
        mode=config.monitor_mode,
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
    )
    if early_stopping_cb is not None:
        callbacks.append(early_stopping_cb)

    if config.sample_generation_every_n_epochs > 0:
        callbacks.append(
            SampleGridCallback(
                output_dir=log_dir / "samples",
                every_n_epochs=config.sample_generation_every_n_epochs,
                conditional=is_conditional,
                num_classes=CIFAR10_NUM_CLASSES,
                samples_per_class=5,
                n_samples=25,
                image_shape=CIFAR10_IMAGE_SHAPE,
                clamp_range=None,
            )
        )

    if config.metric_every_n_epochs > 0:
        callbacks.append(
            MetricCallback(
                metric_fn=MultiScaleFIDMetric(
                    dims=CIFAR10_FID_DIMS,
                    samples_per_class=CIFAR10_FID_SAMPLES_PER_CLASS,
                    batch_size=config.batch_size,
                    conditional=is_conditional,
                    num_classes=CIFAR10_NUM_CLASSES,
                    image_shape=CIFAR10_IMAGE_SHAPE,
                ),
                every_n_epochs=config.metric_every_n_epochs,
            )
        )

    return Trainer(
        strategy="auto",
        accelerator="auto",
        precision=resolve_precision(config.precision),
        max_epochs=config.num_epochs,
        logger=TensorBoardLogger(str(log_dir), name=run_name, version=tb_version),
        callbacks=callbacks,
    )


def train_model(
    config: TrainConfig,
    model,
    train_dataloader,
    val_dataloader,
    lr_overridden: bool = False,
):
    logging_timestamp = None if config.resume else int(time())
    if config.resume:
        print(f"resuming run in checkpoint directory {config.resume}")
    else:
        print(f"timestamp used for logging is {logging_timestamp}")
    trainer = build_trainer(
        config, logging_timestamp=logging_timestamp, lr_overridden=lr_overridden
    )
    print("starting to train the model")
    trainer.fit(model, train_dataloader, val_dataloader, ckpt_path=config.resume)


def main(argv: Optional[Sequence[str]] = None):
    cli_args = build_cli_parser().parse_args(argv)
    config, lr_overridden = resolve_training_config(cli_args, default_cifar10_config())
    print(f"resolved training config: {config}")

    pl.seed_everything(config.seed)

    train_loader, val_loader = load_data(config)
    print("loaded data")

    model = initialize_model(config)
    print("initialized model")

    train_model(config, model, train_loader, val_loader, lr_overridden=lr_overridden)


if __name__ == "__main__":
    main()
