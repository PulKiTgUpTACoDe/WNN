"""Core package for the Weightless Neural Network (WiSARD) Python prototype."""

from .data import load_dataset
from .encoding import encode_binary
from .wisard import WiSARD

__all__ = ["load_dataset", "encode_binary", "WiSARD"]
