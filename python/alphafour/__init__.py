"""AlphaFour: AlphaZero-style Connect 4 (Rust engine + PyTorch networks)."""

from . import _engine  # noqa: F401  (compiled extension)
from ._engine import (  # noqa: F401
    AnalysisEngine,
    Board,
    NN_OUT,
    NUM_PLANES,
    Searcher,
    SelfPlayEngine,
    Solver,
)

__version__ = "0.1.0"
