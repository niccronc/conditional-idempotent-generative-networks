"""Dense image grid rendering and periodic Lightning sample-grid callback."""

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import pytorch_lightning as pl
import torch
from torchvision.utils import save_image


def save_image_grid(
    images: torch.Tensor,
    path: Union[str, Path],
    nrow: int = 5,
    padding: int = 2,
    value_range: Tuple[float, float] = (-1.0, 1.0),
) -> Path:
    """Save a compact, dense image grid (e.g. 5x5 or 5x10) as a PNG image.

    Args:
        images: Image batch of shape ``(N, C, H, W)`` with values in ``value_range``.
        path: Output file path (parent directories are created automatically).
        nrow: Number of images displayed per row.
        padding: Pixel padding between tiles.
        value_range: ``(min, max)`` normalization range for rendering.

    Returns:
        Resolved output :class:`pathlib.Path`.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        images.detach().cpu(),
        out_path,
        nrow=nrow,
        padding=padding,
        normalize=True,
        value_range=value_range,
    )
    return out_path


class SampleGridCallback(pl.Callback):
    """Periodically save fixed-noise sample grids during training.

    Supports both conditional models (generating ``samples_per_class`` rows
    across ``num_classes`` columns, where each row uses the same noise seed
    conditioned on every class) and unconditional models (generating ``n_samples``
    images in a square/dense grid).
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        every_n_epochs: int = 5,
        conditional: bool = True,
        num_classes: int = 10,
        samples_per_class: int = 5,
        n_samples: int = 25,
        nrow: Optional[int] = None,
        image_shape: Sequence[int] = (1, 28, 28),
        clamp_range: Optional[Tuple[float, float]] = (-1.0, 1.0),
        seed: int = 42,
    ):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.every_n_epochs = every_n_epochs
        self.conditional = conditional
        self.num_classes = num_classes
        self.samples_per_class = samples_per_class
        self.n_samples = n_samples
        self.nrow = (num_classes if conditional else 5) if nrow is None else nrow
        self.image_shape = tuple(image_shape)
        self.clamp_range = clamp_range
        self.seed = seed
        self._fixed_noise: Optional[torch.Tensor] = None

    def _get_fixed_noise(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._fixed_noise is None:
            n = self.samples_per_class if self.conditional else self.n_samples
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            z = torch.randn((n, *self.image_shape), generator=gen, dtype=torch.float32)
            if self.clamp_range is not None:
                z = z.clamp(min=self.clamp_range[0], max=self.clamp_range[1])
            self._fixed_noise = z
        return self._fixed_noise.to(device=device, dtype=dtype)

    @torch.no_grad()
    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if self.every_n_epochs <= 0:
            return
        if not trainer.is_global_zero:
            return
        epoch_num = trainer.current_epoch + 1
        if epoch_num % self.every_n_epochs != 0:
            return

        param = next(pl_module.parameters())
        device, dtype = param.device, param.dtype
        noise = self._get_fixed_noise(device=device, dtype=dtype)

        was_training = pl_module.training
        pl_module.eval()
        try:
            if self.conditional:
                # Each row shares one noise seed across all num_classes columns
                rows = []
                for seed_idx in range(self.samples_per_class):
                    z_row = noise[seed_idx : seed_idx + 1].expand(
                        self.num_classes, *self.image_shape
                    )
                    labels = torch.arange(
                        self.num_classes, device=device, dtype=torch.long
                    )
                    out = pl_module(z_row, labels)
                    generated = out[0] if isinstance(out, tuple) else out
                    rows.append(generated)
                images = torch.cat(rows, dim=0)
            else:
                out = pl_module(noise)
                images = out[0] if isinstance(out, tuple) else out

            out_path = self.output_dir / f"samples_epoch_{epoch_num:04d}.png"
            save_image_grid(images, out_path, nrow=self.nrow)
        finally:
            if was_training:
                pl_module.train()
