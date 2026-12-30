# conditional-idempotent-generative-networks
This repo provides supporting code to the `Conditional Idempotent Generative Networks` paper.

## Setup
Clone the repo and install dependencies along with the shared `common/` package from the repository root:
```bash
pip install -r requirements.txt
pip install -e .
```
*(Or equivalently with `uv`: `uv pip install -r requirements.txt && uv pip install -e .`.)*

## Repository Layout
- `common/`: shared dataset-agnostic tensor ops, image losses (`SSIMLoss`, `L1SSIMLoss`), training/eval utilities, transforms, visualization, FID metrics, and Lightning modules.
- `MNIST/`: MNIST (`28×28` grayscale) architectures (`IGN_vanilla`, `CIGN_channel`, `CIGN_filter`), data loader, training (`main.py`), and evaluation (`evaluate.py`).
- `CIFAR10/`: CIFAR-10 (`32×32` RGB) architectures (`IGN_vanilla`, `CIGN_channel`, `CIGN_filter`), data loader, and training (`main.py`).

## Training
Move to `MNIST/` or `CIFAR10/` and run `python main.py`:
```bash
cd MNIST && python main.py
cd CIFAR10 && python main.py -d
```

See `MNIST/README.md` and `CIFAR10/README.md` for full CLI options and training commands.
