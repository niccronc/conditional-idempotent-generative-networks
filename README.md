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
- `common/`: shared dataset-agnostic tensor ops, training/eval utilities, transforms, visualization, FID metrics, and Lightning modules.
- `MNIST/`: MNIST architectures (`IGN_vanilla`, `CIGN_channel`, `CIGN_filter`), data loader, training (`main.py`), and evaluation (`evaluate.py`).

## Training on MNIST
Move to the `MNIST` folder and run:
```bash
cd MNIST
python main.py
```

See `MNIST/README.md` for a discussion of the options available during training and evaluation.
