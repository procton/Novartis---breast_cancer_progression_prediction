"""CPU-first runtime limits with configurable safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, MutableMapping

DEFAULT_MAX_WORKERS = 4
DEFAULT_MAX_THREADS = 6
DEFAULT_MEMORY_LIMIT_GIB = 10.0

THREAD_CAP_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class RuntimeLimits:
    """Resource limits for local CPU-first computation."""

    max_workers: int = DEFAULT_MAX_WORKERS
    max_threads: int = DEFAULT_MAX_THREADS
    memory_limit_gib: float = DEFAULT_MEMORY_LIMIT_GIB

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if self.max_threads < 1:
            raise ValueError("max_threads must be >= 1")
        if self.memory_limit_gib <= 0:
            raise ValueError("memory_limit_gib must be > 0")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "RuntimeLimits":
        env = os.environ if environ is None else environ
        return cls(
            max_workers=int(env.get("NOVARTIS_PFS_MAX_WORKERS", DEFAULT_MAX_WORKERS)),
            max_threads=int(env.get("NOVARTIS_PFS_MAX_THREADS", DEFAULT_MAX_THREADS)),
            memory_limit_gib=float(
                env.get("NOVARTIS_PFS_MEMORY_LIMIT_GIB", DEFAULT_MEMORY_LIMIT_GIB)
            ),
        )


def apply_thread_caps(
    limits: RuntimeLimits | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Cap BLAS/OpenMP thread variables to ``limits.max_threads``.

    Existing values below the cap are preserved. Missing or invalid values are
    set to the safe cap. Returns the effective thread environment mapping.
    """

    limits = limits or RuntimeLimits()
    env = os.environ if environ is None else environ
    effective: dict[str, str] = {}
    for name in THREAD_CAP_ENV_VARS:
        current = env.get(name)
        try:
            value = int(current) if current is not None else None
        except ValueError:
            value = None
        if value is None or value < 1 or value > limits.max_threads:
            value = limits.max_threads
        env[name] = str(value)
        effective[name] = str(value)
    return effective
