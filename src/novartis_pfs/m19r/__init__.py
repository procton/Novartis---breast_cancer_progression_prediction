"""M19R independent, development-only scientific review diagnostics.

This package contains no model-training or candidate-selection functionality.
"""

from .diagnostics import (
    M19RDiagnosticError,
    admissible_pair_units,
    load_review_config,
    sha256_file,
)

__all__ = [
    "M19RDiagnosticError",
    "admissible_pair_units",
    "load_review_config",
    "sha256_file",
]
