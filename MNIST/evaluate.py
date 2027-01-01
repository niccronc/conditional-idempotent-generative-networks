"""In-memory FID evaluation and dense sample-grid export for Vanilla IGN and CIGN."""

from argparse import ArgumentParser
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST

from MNIST.CIGN_channel.model_with_channel_conditioning import CIGNWithChannelConditioning
from MNIST.CIGN_filter.model_with_filter_conditioning import CIGNWithFilterConditioning
from MNIST.IGN_vanilla.model import VanillaIGN
from MNIST.data import build_mnist_transforms
from common.lightning_modules import (
    IdempotentNetworkWithConditioning,
    VanillaIdempotentNetwork,
)
from common.metrics import (
    DEFAULT_FID_DIMS,
    build_inception_extractor,
    compute_multiscale_fid,
    extract_multiscale_activations,
    resolve_device,
    summarize_per_class_fid,
)
from common.training import sample_prior
from common.visualization import save_image_grid


def argument_parser(argv: Optional[Sequence[str]] = None):
    parser = ArgumentParser(
        description="Evaluate trained Vanilla IGN or CIGN checkpoints (in-memory FID + dense grids)."
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Path to Lightning .ckpt file")
    parser.add_argument(
        "-c",
        "--conditioning",
        type=str,
        choices=["none", "channel", "filter"],
        default="none",
        help="Model type to load ('none' for vanilla IGN, or 'channel'/'filter' for CIGN)",
    )
    parser.add_argument("-ld", "--latent-dim", type=int, default=64, help="Latent dimension")
    parser.add_argument(
        "-id", "--intermediate-dim", type=int, default=128, help="Intermediate dimension"
    )
    parser.add_argument(
        "-ed", "--embedding-dim", type=int, default=5, help="Label embedding dimension (CIGN)"
    )
    parser.add_argument(
        "--cond-channels",
        type=int,
        default=1,
        help="Number of spatial conditioning channels per layer (Channel CIGN, default: 1)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.15,
        help="Dropout probability in discriminator and generator",
    )
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10000,
        help="Total generated samples for unconditional vanilla IGN FID",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=1000,
        help="Generated samples per class for conditional WCFID and overall FID",
    )
    parser.add_argument("-b", "--batch-size", type=int, default=128, help="Evaluation batch size")
    parser.add_argument(
        "--dims",
        type=int,
        nargs="+",
        default=list(DEFAULT_FID_DIMS),
        help="Inception-v3 feature dimensions (default: 64 192 768)",
    )
    parser.add_argument("--data-root", type=str, default="mnist", help="MNIST dataset root")
    parser.add_argument(
        "-d", "--download", action="store_true", help="Download MNIST validation split if missing"
    )
    parser.add_argument(
        "--out-dir", type=str, default="eval_outputs", help="Directory for grids and metrics.json"
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device ('auto', 'cuda', 'mps', or 'cpu')"
    )
    parser.add_argument("-s", "--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--skip-fid",
        action="store_true",
        help="Only export the dense sample grid without running Inception-v3 FID",
    )
    return parser.parse_args(argv)


def load_trained_module(
    ckpt_path: Union[str, Path],
    conditioning: str,
    latent_dim: int,
    intermediate_dim: int,
    embedding_dim: int = 5,
    dropout: float = 0.15,
    num_classes: int = 10,
    device: Optional[torch.device] = None,
    cond_channels: int = 1,
):
    """Load a trained Vanilla IGN or CIGN Lightning checkpoint onto ``device``."""
    target_device = resolve_device("auto") if device is None else device

    if conditioning == "none":
        net = VanillaIGN(
            data_channels=1,
            latent_dim=latent_dim,
            intermediate_dim=intermediate_dim,
            dropout_prob=dropout,
        )
        module = VanillaIdempotentNetwork.load_from_checkpoint(
            str(ckpt_path),
            model=net,
            map_location=target_device,
        )
    else:
        prior = torch.distributions.Normal(torch.zeros(1, 28, 28), torch.ones(1, 28, 28))
        if conditioning == "filter":
            net = CIGNWithFilterConditioning(
                data_channels=1,
                latent_dim=latent_dim,
                intermediate_dim=intermediate_dim,
                embedding_dim=embedding_dim,
                dropout_prob=dropout,
                num_classes=num_classes,
            )
        else:
            net = CIGNWithChannelConditioning(
                data_channels=1,
                latent_dim=latent_dim,
                intermediate_dim=intermediate_dim,
                embedding_dim=embedding_dim,
                dropout_prob=dropout,
                num_classes=num_classes,
                cond_channels=cond_channels,
            )
        module = IdempotentNetworkWithConditioning.load_from_checkpoint(
            str(ckpt_path),
            prior=prior,
            model=net,
            num_classes=num_classes,
            map_location=target_device,
        )

    return module.to(target_device).eval()


@torch.no_grad()
def export_dense_grid(
    module: nn.Module,
    conditioning: str,
    out_dir: Union[str, Path],
    device: torch.device,
    num_classes: int = 10,
    samples_per_class: int = 5,
    n_samples: int = 25,
    clamp_range: Optional[Tuple[float, float]] = None,
    seed: int = 0,
) -> Path:
    """Export a publication-ready dense grid PNG (5x5 for vanilla IGN, 5x10 for CIGN)."""
    module.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if conditioning == "none":
        noise = torch.randn((n_samples, 1, 28, 28), generator=gen, dtype=torch.float32)
        if clamp_range is not None:
            noise = noise.clamp(min=clamp_range[0], max=clamp_range[1])
        out = module(noise.to(device))
        images = out[0] if isinstance(out, tuple) else out
        grid_path = Path(out_dir) / "vanilla_ign_grid_5x5.png"
        return save_image_grid(images, grid_path, nrow=5)

    # Conditional: each row shares one noise seed across all num_classes columns
    noise = torch.randn((samples_per_class, 1, 28, 28), generator=gen, dtype=torch.float32)
    if clamp_range is not None:
        noise = noise.clamp(min=clamp_range[0], max=clamp_range[1])
    noise = noise.to(device)

    rows = []
    labels = torch.arange(num_classes, device=device, dtype=torch.long)
    for idx in range(samples_per_class):
        z_row = noise[idx : idx + 1].expand(num_classes, 1, 28, 28)
        out = module(z_row, labels)
        rows.append(out[0] if isinstance(out, tuple) else out)
    images = torch.cat(rows, dim=0)
    grid_path = Path(out_dir) / f"cign_{conditioning}_grid_{samples_per_class}x{num_classes}.png"
    return save_image_grid(images, grid_path, nrow=num_classes)


@torch.no_grad()
def _iter_generated_unconditional(
    module: nn.Module,
    num_samples: int,
    batch_size: int,
    device: torch.device,
    clamp_range: Optional[Tuple[float, float]],
) -> Iterator[torch.Tensor]:
    remaining = num_samples
    while remaining > 0:
        cur = min(batch_size, remaining)
        z = sample_prior((cur, 1, 28, 28), device=device, clamp_range=clamp_range)
        out = module(z)
        yield out[0] if isinstance(out, tuple) else out
        remaining -= cur


@torch.no_grad()
def _iter_generated_for_class(
    module: nn.Module,
    class_idx: int,
    num_samples: int,
    batch_size: int,
    device: torch.device,
    clamp_range: Optional[Tuple[float, float]],
) -> Iterator[torch.Tensor]:
    remaining = num_samples
    while remaining > 0:
        cur = min(batch_size, remaining)
        z = sample_prior((cur, 1, 28, 28), device=device, clamp_range=clamp_range)
        y = torch.full((cur,), class_idx, dtype=torch.long, device=device)
        out = module(z, y)
        yield out[0] if isinstance(out, tuple) else out
        remaining -= cur


def evaluate_module(
    module: nn.Module,
    conditioning: str,
    val_dataset: Optional[Dataset],
    out_dir: Union[str, Path],
    device: torch.device,
    dims: Sequence[int] = DEFAULT_FID_DIMS,
    num_samples: int = 10000,
    samples_per_class: int = 1000,
    batch_size: int = 128,
    num_classes: int = 10,
    clamp_range: Optional[Tuple[float, float]] = None,
    seed: int = 0,
    skip_fid: bool = False,
    feature_extractor: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run grid export and (optionally) in-memory multi-scale FID evaluation."""
    torch.manual_seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    grid_path = export_dense_grid(
        module=module,
        conditioning=conditioning,
        out_dir=out_path,
        device=device,
        num_classes=num_classes,
        clamp_range=clamp_range,
        seed=seed,
    )

    results: Dict[str, Any] = {
        "conditioning": conditioning,
        "dims": list(dims),
        "grid_path": str(grid_path),
    }

    if skip_fid:
        metrics_path = out_path / "metrics.json"
        metrics_path.write_text(json.dumps(results, indent=2) + "\n")
        return results

    if val_dataset is None:
        raise ValueError("val_dataset is required unless skip_fid=True.")

    extractor = (
        build_inception_extractor(dims=dims, device=device)
        if feature_extractor is None
        else feature_extractor.to(device).eval()
    )

    # Single pass over real validation split (also tracking labels for per-class WCFID)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    real_labels_list: List[np.ndarray] = []

    def _real_batches() -> Iterator[torch.Tensor]:
        for images, labels in val_loader:
            real_labels_list.append(labels.numpy())
            yield images

    real_acts = extract_multiscale_activations(
        _real_batches(), extractor, dims=dims, device=device
    )
    real_labels = np.concatenate(real_labels_list, axis=0)

    if conditioning == "none":
        fake_acts = extract_multiscale_activations(
            _iter_generated_unconditional(
                module, num_samples, batch_size, device, clamp_range
            ),
            extractor,
            dims=dims,
            device=device,
        )
        results["num_samples"] = num_samples
        results["overall_fid"] = compute_multiscale_fid(real_acts, fake_acts, dims=dims)
    else:
        per_class_fids: Dict[int, Dict[str, float]] = {}
        all_fake_by_dim: Dict[int, List[np.ndarray]] = {dim: [] for dim in dims}

        for class_idx in range(num_classes):
            class_mask = real_labels == class_idx
            real_class_acts = {dim: real_acts[dim][class_mask] for dim in dims}
            fake_class_acts = extract_multiscale_activations(
                _iter_generated_for_class(
                    module, class_idx, samples_per_class, batch_size, device, clamp_range
                ),
                extractor,
                dims=dims,
                device=device,
            )
            per_class_fids[class_idx] = compute_multiscale_fid(
                real_class_acts, fake_class_acts, dims=dims
            )
            for dim in dims:
                all_fake_by_dim[dim].append(fake_class_acts[dim])

        fake_all_acts = {
            dim: np.concatenate(all_fake_by_dim[dim], axis=0) for dim in dims
        }
        results["samples_per_class"] = samples_per_class
        results["overall_fid"] = compute_multiscale_fid(
            real_acts, fake_all_acts, dims=dims
        )
        results["wcfid"] = summarize_per_class_fid(per_class_fids, dims=dims)
        results["per_class_fid"] = {str(k): v for k, v in per_class_fids.items()}

    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def format_metrics_summary(results: Dict[str, Any]) -> str:
    """Format evaluation metrics into a concise printable summary."""
    lines = [
        f"Conditioning: {results['conditioning']}",
        f"Sample grid:  {results['grid_path']}",
    ]
    if "overall_fid" in results:
        lines.append("Overall FID (10k vs MNIST val):")
        for key, val in results["overall_fid"].items():
            lines.append(f"  {key}: {val:.4f}")
    if "wcfid" in results:
        lines.append("Within-Class FID (WCFID across classes):")
        for key, stats in results["wcfid"].items():
            lines.append(
                f"  {key}: mean={stats['mean']:.4f}, min={stats['min']:.4f}, max={stats['max']:.4f}"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = argument_parser(argv)
    device = resolve_device(args.device)

    module = load_trained_module(
        ckpt_path=args.ckpt,
        conditioning=args.conditioning,
        latent_dim=args.latent_dim,
        intermediate_dim=args.intermediate_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        num_classes=args.num_classes,
        device=device,
        cond_channels=args.cond_channels,
    )

    val_dataset = None
    if not args.skip_fid:
        _, val_transform = build_mnist_transforms()
        val_dataset = MNIST(
            root=args.data_root,
            train=False,
            download=args.download,
            transform=val_transform,
        )

    results = evaluate_module(
        module=module,
        conditioning=args.conditioning,
        val_dataset=val_dataset,
        out_dir=args.out_dir,
        device=device,
        dims=args.dims,
        num_samples=args.num_samples,
        samples_per_class=args.samples_per_class,
        batch_size=args.batch_size,
        num_classes=args.num_classes,
        clamp_range=None,
        seed=args.seed,
        skip_fid=args.skip_fid,
    )
    print(format_metrics_summary(results))


if __name__ == "__main__":
    main()
