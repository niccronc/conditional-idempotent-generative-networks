"""Training entry point for Vanilla IGN and CIGN on CIFAR-10 (32x32 RGB)."""

from argparse import ArgumentParser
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
from CIFAR10.data import create_cifar10_dataloaders
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.metrics import MultiScaleFIDMetric
from common.training import (
    MetricCallback,
    RunConfigCallback,
    build_checkpoint_callbacks,
    extract_run_config,
    parse_args_with_explicit,
    resolve_precision,
    resolve_resume_args,
    resolve_run_dirs,
)
from common.visualization import SampleGridCallback

CIFAR10_IMAGE_SHAPE = (3, 32, 32)
CIFAR10_NUM_CLASSES = 10
CIFAR10_FID_DIMS = (64, 192, 768, 2048)
CIFAR10_FID_SAMPLES_PER_CLASS = 250


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Train Vanilla IGN or CIGN on CIFAR-10 (32x32 RGB)")
    parser.add_argument("-s", "--seed", type=int, help="Random seed", default=0)
    parser.add_argument(
        "-ld",
        "--latent-dim",
        type=int,
        help="Base channel width (96 recommended, 128 larger)",
        default=96,
    )
    parser.add_argument(
        "-id", "--intermediate-dim", type=int, help="Bottleneck latent dimension", default=512
    )
    parser.add_argument(
        "-ed", "--embedding-dim", type=int, help="Class embedding dimension (CIGN)", default=32
    )
    parser.add_argument(
        "--dropout", type=float, help="Dropout probability in discriminator and generator", default=0.15
    )
    parser.add_argument("-lr", "--learning-rate", type=float, help="Learning rate", default=1e-4)
    parser.add_argument("-b", "--batch-size", type=int, help="Batch size", default=128)
    parser.add_argument("-e", "--num-epochs", type=int, help="Number of training epochs", default=100)
    parser.add_argument(
        "-w", "--num-workers", type=int, help="Number of DataLoader workers", default=0
    )
    parser.add_argument(
        "-c",
        "--conditioning",
        type=str,
        choices=["channel", "filter", "none"],
        help="Conditioning approach ('none' trains an unconditional vanilla IGN baseline)",
        default="channel",
    )
    parser.add_argument(
        "-d", "--download", help="Download CIFAR-10 from torchvision source", action="store_true"
    )
    parser.add_argument("--data-root", type=str, help="Directory for CIFAR-10 dataset", default="cifar10")
    parser.add_argument("--out-dir", type=str, help="Base output directory for logs/checkpoints", default=".")
    parser.add_argument(
        "--noise-std",
        type=float,
        help="Optional Gaussian noise std added to training images in [-1, 1] (default: 0.0)",
        default=0.0,
    )
    parser.add_argument(
        "--precision",
        type=str,
        help="Trainer precision ('auto' uses '16-mixed' on CUDA, '32-true' otherwise)",
        default="auto",
    )
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume training", default=None)
    parser.add_argument("--lrec-w", type=float, help="Reconstruction loss weight", default=20.0)
    parser.add_argument("--lidem-noise-w", type=float, help="Noise idempotence loss weight", default=20.0)
    parser.add_argument("--ltight-noise-w", type=float, help="Noise tightness loss weight", default=2.5)
    parser.add_argument("--lidem-mismatch-w", type=float, help="Mismatch idempotence loss weight", default=3.0)
    parser.add_argument("--ltight-mismatch-w", type=float, help="Mismatch tightness loss weight", default=1.0)
    parser.add_argument(
        "--num-mismatches",
        type=int,
        help="Mismatched labels sampled per image (default: all K-1=9)",
        default=None,
    )
    parser.add_argument(
        "--tightness-loss-ratio-cap",
        type=float,
        help="Optional Shocher et al. tanh tightness loss ratio cap a (e.g. 1.5); None disables capping",
        default=None,
    )
    parser.add_argument(
        "--sample-generation-every-n-epochs",
        type=int,
        help="Save a fixed-noise RGB sample grid every N epochs (0 disables)",
        default=5,
    )
    parser.add_argument(
        "--metric-every-n-epochs",
        type=int,
        help="Evaluate and log validation metrics (multi-scale FID) every N epochs (0 disables)",
        default=5,
    )
    return parser


def argument_parser(argv: Optional[Sequence[str]] = None):
    return build_argument_parser().parse_args(argv)


def load_data(args):
    return create_cifar10_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        data_root=args.data_root,
        noise_std=args.noise_std,
        horizontal_flip=True,
    )


def initialize_model(args):
    if args.conditioning == "none":
        net = VanillaIGN(
            data_channels=CIFAR10_IMAGE_SHAPE[0],
            latent_dim=args.latent_dim,
            intermediate_dim=args.intermediate_dim,
            dropout_prob=args.dropout,
        )
        return VanillaIdempotentNetwork(
            model=net,
            lr=args.learning_rate,
            lrec_w=args.lrec_w,
            lidem_w=args.lidem_noise_w,
            ltight_w=args.ltight_noise_w,
            image_shape=CIFAR10_IMAGE_SHAPE,
            tightness_loss_ratio_cap=args.tightness_loss_ratio_cap,
        )

    prior = torch.distributions.Normal(
        torch.zeros(*CIFAR10_IMAGE_SHAPE),
        torch.ones(*CIFAR10_IMAGE_SHAPE),
    )
    if args.conditioning == "filter":
        net = CIGNWithFilterConditioning(
            data_channels=CIFAR10_IMAGE_SHAPE[0],
            latent_dim=args.latent_dim,
            intermediate_dim=args.intermediate_dim,
            embedding_dim=args.embedding_dim,
            dropout_prob=args.dropout,
            num_classes=CIFAR10_NUM_CLASSES,
        )
    else:
        net = CIGNWithChannelConditioning(
            data_channels=CIFAR10_IMAGE_SHAPE[0],
            latent_dim=args.latent_dim,
            intermediate_dim=args.intermediate_dim,
            embedding_dim=args.embedding_dim,
            dropout_prob=args.dropout,
            num_classes=CIFAR10_NUM_CLASSES,
        )
    return IdempotentNetworkWithConditioning(
        prior=prior,
        model=net,
        lr=args.learning_rate,
        lrec_w=args.lrec_w,
        lidem_noise_w=args.lidem_noise_w,
        ltight_noise_w=args.ltight_noise_w,
        lidem_mismatch_w=args.lidem_mismatch_w,
        ltight_mismatch_w=args.ltight_mismatch_w,
        num_classes=CIFAR10_NUM_CLASSES,
        num_mismatches=args.num_mismatches,
        image_shape=CIFAR10_IMAGE_SHAPE,
        tightness_loss_ratio_cap=args.tightness_loss_ratio_cap,
    )


def build_trainer(
    args,
    logging_timestamp: Optional[int] = None,
    lr_overridden: bool = False,
) -> Trainer:
    is_conditional = args.conditioning != "none"
    ckpt_dir, log_dir, run_name, tb_version = resolve_run_dirs(
        args, logging_timestamp=logging_timestamp
    )

    callbacks = build_checkpoint_callbacks(ckpt_dir=ckpt_dir, monitor="val/loss", mode="min")
    callbacks.append(
        RunConfigCallback(
            run_config=extract_run_config(args),
            override_lr=args.learning_rate if lr_overridden else None,
        )
    )

    if args.sample_generation_every_n_epochs > 0:
        callbacks.append(
            SampleGridCallback(
                output_dir=log_dir / "samples",
                every_n_epochs=args.sample_generation_every_n_epochs,
                conditional=is_conditional,
                num_classes=CIFAR10_NUM_CLASSES,
                samples_per_class=5,
                n_samples=25,
                image_shape=CIFAR10_IMAGE_SHAPE,
                clamp_range=None,
            )
        )

    if args.metric_every_n_epochs > 0:
        callbacks.append(
            MetricCallback(
                metric_fn=MultiScaleFIDMetric(
                    dims=CIFAR10_FID_DIMS,
                    samples_per_class=CIFAR10_FID_SAMPLES_PER_CLASS,
                    batch_size=args.batch_size,
                    conditional=is_conditional,
                    num_classes=CIFAR10_NUM_CLASSES,
                    image_shape=CIFAR10_IMAGE_SHAPE,
                ),
                every_n_epochs=args.metric_every_n_epochs,
            )
        )

    return Trainer(
        strategy="auto",
        accelerator="auto",
        precision=resolve_precision(args.precision),
        max_epochs=args.num_epochs,
        logger=TensorBoardLogger(str(log_dir), name=run_name, version=tb_version),
        callbacks=callbacks,
    )


def train_model(args, model, train_dataloader, val_dataloader, lr_overridden: bool = False):
    logging_timestamp = None if args.resume else int(time())
    if args.resume:
        print(f"resuming run in checkpoint directory {args.resume}")
    else:
        print(f"timestamp used for logging is {logging_timestamp}")
    trainer = build_trainer(
        args, logging_timestamp=logging_timestamp, lr_overridden=lr_overridden
    )
    print("starting to train the model")
    trainer.fit(model, train_dataloader, val_dataloader, ckpt_path=args.resume)


def main(argv: Optional[Sequence[str]] = None):
    parser = build_argument_parser()
    args, explicit_keys = parse_args_with_explicit(parser, argv)
    args, lr_overridden = resolve_resume_args(args, explicit_keys)
    print(f"parsed arguments as {args}")

    pl.seed_everything(args.seed)

    train_loader, val_loader = load_data(args)
    print("loaded data")

    model = initialize_model(args)
    print("initialized model")

    train_model(args, model, train_loader, val_loader, lr_overridden=lr_overridden)


if __name__ == "__main__":
    main()
