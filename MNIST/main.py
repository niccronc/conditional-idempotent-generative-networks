"""Training entry point for Conditional Idempotent Generative Networks on MNIST."""

from argparse import ArgumentParser
from pathlib import Path
from time import time
from typing import Optional, Sequence

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import torch

from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.CIGN_filter.model_with_filter_conditioning import CIGNWithFilterConditioning
from MNIST.IGN_vanilla.model import VanillaIGN
from MNIST.data import create_mnist_dataloaders
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.training import resolve_precision
from common.visualization import SampleGridCallback


def argument_parser(argv: Optional[Sequence[str]] = None):
    parser = ArgumentParser(description="Parse training arguments")
    parser.add_argument("-s", "--seed", type=int, help="Random seed", default=0)
    parser.add_argument("-ld", "--latent-dim", type=int, help="Latent dimension", default=16)
    parser.add_argument("-id", "--intermediate-dim", type=int, help="Intermediate dimension", default=512)
    parser.add_argument("-ed", "--embedding-dim", type=int, help="Embedding dimension", default=10)
    parser.add_argument("-lr", "--learning-rate", type=float, help="Learning rate", default=1e-4)
    parser.add_argument("-b", "--batch-size", type=int, help="Batch size", default=256)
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
        "-d", "--download", help="Download the dataset from source", action="store_true"
    )
    parser.add_argument("--data-root", type=str, help="Directory for MNIST dataset", default="mnist")
    parser.add_argument("--out-dir", type=str, help="Base output directory for logs/checkpoints", default=".")
    parser.add_argument("--strategy", type=str, help="Lightning Trainer strategy", default="auto")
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
        "--no-clamp-prior",
        action="store_true",
        help="Disable clamping sampled Gaussian prior noise to [-1, 1]",
    )
    parser.add_argument(
        "--sample-every-n-epochs",
        type=int,
        help="Save a fixed-noise sample grid every N epochs (0 disables)",
        default=5,
    )
    return parser.parse_args(argv)


def load_data(args):
    return create_mnist_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        data_root=args.data_root,
    )


def initialize_model(args):
    if args.conditioning == "none":
        net = VanillaIGN(
            data_channels=1,
            latent_dim=args.latent_dim,
            intermediate_dim=args.intermediate_dim,
        )
        return VanillaIdempotentNetwork(
            model=net,
            lr=args.learning_rate,
            lrec_w=args.lrec_w,
            lidem_w=args.lidem_noise_w,
            ltight_w=args.ltight_noise_w,
            clamp_prior=not args.no_clamp_prior,
            image_shape=(1, args.image_size, args.image_size),
        )

    prior = torch.distributions.Normal(
        torch.zeros(1, args.image_size, args.image_size),
        torch.ones(1, args.image_size, args.image_size),
    )
    if args.conditioning == "filter":
        net = CIGNWithFilterConditioning(
            data_channels=1,
            latent_dim=args.latent_dim,
            intermediate_dim=args.intermediate_dim,
            embedding_dim=args.embedding_dim,
        )
    else:
        net = CIGNWithChannelConditioning(
            data_channels=1,
            latent_dim=args.latent_dim,
            intermediate_dim=args.intermediate_dim,
            embedding_dim=args.embedding_dim,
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
        num_mismatches=args.num_mismatches,
        clamp_prior=not args.no_clamp_prior,
    )


def build_trainer(args, logging_timestamp: Optional[int] = None) -> Trainer:
    ts = int(time()) if logging_timestamp is None else logging_timestamp
    base_dir = Path(args.out_dir)
    is_conditional = args.conditioning != "none"

    if is_conditional:
        ckpt_dir = base_dir / f"checkpoints_with_{args.conditioning}_conditioning" / str(ts)
        log_dir = base_dir / f"{args.conditioning}_conditioning" / str(ts)
        run_name = f"CIGN_with_{args.conditioning}_conditioning_{ts}"
    else:
        ckpt_dir = base_dir / "checkpoints_vanilla_ign" / str(ts)
        log_dir = base_dir / "vanilla_ign" / str(ts)
        run_name = f"IGN_vanilla_{ts}"

    callbacks = [
        ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            dirpath=str(ckpt_dir),
            filename="best_checkpoint",
            save_top_k=1,
            save_last=True,
            enable_version_counter=False,
            every_n_epochs=1,
            verbose=True,
        )
    ]

    if args.sample_every_n_epochs > 0:
        callbacks.append(
            SampleGridCallback(
                output_dir=log_dir / "samples",
                every_n_epochs=args.sample_every_n_epochs,
                conditional=is_conditional,
                num_classes=10,
                samples_per_class=5,
                n_samples=25,
                clamp_range=None if args.no_clamp_prior else (-1.0, 1.0),
            )
        )

    return Trainer(
        strategy=args.strategy,
        accelerator="auto",
        precision=resolve_precision(args.precision),
        max_epochs=args.num_epochs,
        logger=TensorBoardLogger(str(log_dir), name=run_name),
        callbacks=callbacks,
    )


def train_model(args, model, train_dataloader, val_dataloader):
    logging_timestamp = int(time())
    print(f"timestamp used for logging is {logging_timestamp}")
    trainer = build_trainer(args, logging_timestamp=logging_timestamp)
    print("starting to train the model")
    trainer.fit(model, train_dataloader, val_dataloader, ckpt_path=args.resume)


def main():
    args = argument_parser()
    args.image_size = 28  # MNIST size
    print(f"parsed arguments as {args}")

    pl.seed_everything(args.seed)

    train_loader, val_loader = load_data(args)
    print("loaded data")

    model = initialize_model(args)
    print("initialized model")

    train_model(args, model, train_loader, val_loader)


if __name__ == "__main__":
    main()
