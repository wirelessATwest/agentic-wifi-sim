"""Agentic multi-AP Wi-Fi simulator."""

__version__ = "0.1.0"

from .config import FairStrategy, SimConfig, nesxr26_config  # noqa: E402,F401
from .runner import run_scheme  # noqa: E402,F401
