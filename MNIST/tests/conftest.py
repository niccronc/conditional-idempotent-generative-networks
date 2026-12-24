"""Pytest configuration ensuring MNIST package modules are importable."""

import sys
from pathlib import Path

MNIST_DIR = Path(__file__).resolve().parents[1]
if str(MNIST_DIR) not in sys.path:
    sys.path.insert(0, str(MNIST_DIR))
