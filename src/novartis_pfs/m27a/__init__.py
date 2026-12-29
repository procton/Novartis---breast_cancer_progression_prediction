"""M27A synthetic-only block-information statistical engine and calibration."""

from .config import (
    M27A_CANDIDATE_ID,
    M27A_CONFIG_CANONICAL_SHA256,
    M27A_CONFIG_FILE_SHA256,
    M27A_CONFIG_PATH,
    M27A_STARTING_CHECKPOINT,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m27a_config,
)

__all__ = [
    "M27A_CANDIDATE_ID",
    "M27A_CONFIG_CANONICAL_SHA256",
    "M27A_CONFIG_FILE_SHA256",
    "M27A_CONFIG_PATH",
    "M27A_STARTING_CHECKPOINT",
    "experiment_fingerprint",
    "implementation_fingerprint",
    "load_m27a_config",
]
