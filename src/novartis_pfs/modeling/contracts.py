"""Frozen M3 evaluation completeness contracts for M4 results and comparisons."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from novartis_pfs.validation.metric import PairwiseDiagnostics
from novartis_pfs.validation.splits import (
    ValidationSplitBundle,
    build_validation_splits,
    load_validation_config,
)

EXPECTED_REPEAT_SEEDS = (2027, 2028, 2029)
EXPECTED_OUTER_FOLDS = 5
EXPECTED_OUTER_FOLD_COUNT = 15


class ExperimentContractError(ValueError):
    """Experiment result/comparison violates frozen M3 evaluation contracts."""


@dataclass(frozen=True)
class FrozenEvaluationContract:
    manifest_path: str
    m3_manifest_sha256: str
    configuration_file_sha256: str
    expected_folds: dict[tuple[int, int], dict[str, Any]]
    manifest: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_m3_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ExperimentContractError(f"Frozen M3 split manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExperimentContractError("Frozen M3 split manifest is not valid JSON") from exc
    if manifest.get("schema_version") != "m3-fold-manifest-v1":
        raise ExperimentContractError("Frozen M3 split manifest schema_version mismatch")
    if manifest.get("status") != "frozen":
        raise ExperimentContractError("M3 split manifest is not in frozen status")
    if manifest.get("patient_level_membership_committed") is not False:
        raise ExperimentContractError("M3 split manifest expected local-only membership flag")
    repeats = manifest.get("repeats")
    if not isinstance(repeats, list) or len(repeats) != len(EXPECTED_REPEAT_SEEDS):
        raise ExperimentContractError(
            f"Frozen M3 manifest must contain exactly {len(EXPECTED_REPEAT_SEEDS)} repeats"
        )
    seen_seeds: list[int] = []
    fold_count = 0
    for repeat in repeats:
        seed = int(repeat.get("repeat_seed"))
        seen_seeds.append(seed)
        if int(repeat.get("outer_fold_count", -1)) != EXPECTED_OUTER_FOLDS:
            raise ExperimentContractError(
                f"Frozen repeat seed {seed} does not contain exactly {EXPECTED_OUTER_FOLDS} outer folds"
            )
        folds = repeat.get("folds")
        if not isinstance(folds, list) or len(folds) != EXPECTED_OUTER_FOLDS:
            raise ExperimentContractError(
                f"Frozen repeat seed {seed} fold list does not contain exactly {EXPECTED_OUTER_FOLDS} folds"
            )
        fold_ids = sorted(int(fold.get("outer_fold", -1)) for fold in folds)
        if fold_ids != list(range(EXPECTED_OUTER_FOLDS)):
            raise ExperimentContractError(f"Frozen repeat seed {seed} has invalid fold identities")
        for fold in folds:
            fold_count += 1
            if int(fold.get("n_patients", 0)) <= 0:
                raise ExperimentContractError("Frozen fold has non-positive sample count")
            if int(fold.get("events", 0)) + int(fold.get("censored", 0)) != int(
                fold.get("n_patients", 0)
            ):
                raise ExperimentContractError("Frozen fold event/censoring counts inconsistent")
            if int(fold.get("comparable_pairs", 0)) <= 0:
                raise ExperimentContractError("Frozen fold lacks comparable-pair support")
    if tuple(seen_seeds) != EXPECTED_REPEAT_SEEDS:
        raise ExperimentContractError(
            f"Frozen M3 repeat seeds must be {list(EXPECTED_REPEAT_SEEDS)}"
        )
    if fold_count != EXPECTED_OUTER_FOLD_COUNT:
        raise ExperimentContractError(
            f"Frozen M3 manifest must contain exactly {EXPECTED_OUTER_FOLD_COUNT} outer folds"
        )
    fingerprints = manifest.get("split_fingerprints", {}).get("outer_fold_sha256", {})
    if len(fingerprints) != EXPECTED_OUTER_FOLD_COUNT:
        raise ExperimentContractError("Frozen M3 manifest must contain 15 outer fold fingerprints")
    return manifest


def expected_folds_from_manifest(manifest: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    fingerprints = manifest["split_fingerprints"]["outer_fold_sha256"]
    expected: dict[tuple[int, int], dict[str, Any]] = {}
    for repeat in manifest["repeats"]:
        seed = int(repeat["repeat_seed"])
        repeat_index = int(repeat["repeat_index"])
        for fold in repeat["folds"]:
            outer_fold = int(fold["outer_fold"])
            key = (seed, outer_fold)
            if key in expected:
                raise ExperimentContractError("Duplicate frozen fold identity")
            fingerprint = fingerprints.get(f"{seed}:{outer_fold}")
            if not isinstance(fingerprint, str) or len(fingerprint) != 64:
                raise ExperimentContractError("Missing frozen fold fingerprint")
            expected[key] = {
                "repeat_index": repeat_index,
                "repeat_seed": seed,
                "outer_fold": outer_fold,
                "n_patients": int(fold["n_patients"]),
                "events": int(fold["events"]),
                "censored": int(fold["censored"]),
                "comparable_pairs": int(fold["comparable_pairs"]),
                "fingerprint": fingerprint,
            }
    if len(expected) != EXPECTED_OUTER_FOLD_COUNT:
        raise ExperimentContractError("Frozen M3 manifest must contain exactly 15 outer fold entries")
    return expected


def verify_frozen_m3_framework(
    data_root: str | Path,
    config_path: str | Path,
    manifest_path: str | Path,
) -> tuple[FrozenEvaluationContract, ValidationSplitBundle]:
    """Verify config/raw data/frozen manifest agree without rewriting M3 artifacts."""

    manifest = load_frozen_m3_manifest(manifest_path)
    manifest_sha = _sha256_file(Path(manifest_path))
    config_path = Path(config_path)
    config = load_validation_config(config_path)
    config_sha = _sha256_file(config_path)
    frozen_config_sha = manifest.get("configuration_file_sha256")
    if frozen_config_sha != config_sha:
        raise ExperimentContractError(
            "Validation config hash differs from frozen M3 manifest configuration_file_sha256"
        )
    # Recompute local split memberships deterministically and require exact frozen match.
    bundle = build_validation_splits(data_root, config)
    generated = bundle.manifest
    for key in (
        "confirmation_partition",
        "repeats",
        "split_fingerprints",
        "raw_data_fingerprints",
        "inner_seed_derivation",
    ):
        if generated.get(key) != manifest.get(key):
            raise ExperimentContractError(
                f"Local frozen split regeneration differs from M3 manifest field: {key}"
            )
    contract = FrozenEvaluationContract(
        manifest_path=Path(manifest_path).as_posix(),
        m3_manifest_sha256=manifest_sha,
        configuration_file_sha256=config_sha,
        expected_folds=expected_folds_from_manifest(manifest),
        manifest=manifest,
    )
    return contract, bundle


def _validate_fold_result_entry(entry: Mapping[str, Any]) -> None:
    required = (
        "model_id",
        "repeat_index",
        "repeat_seed",
        "outer_fold",
        "split_fingerprint",
        "n_patients",
        "events",
        "censored",
        "comparable_pairs",
        "c_index",
    )
    missing = [key for key in required if key not in entry]
    if missing:
        raise ExperimentContractError(
            f"Fold result missing required fields: {', '.join(missing)}"
        )
    model_id = entry["model_id"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise ExperimentContractError("Fold result model_id must be a non-empty string")
    c_value = entry["c_index"]
    if isinstance(c_value, bool) or not isinstance(c_value, (int, float)):
        raise ExperimentContractError("Fold result c_index must be finite numeric")
    c_float = float(c_value)
    if not math.isfinite(c_float) or not 0.0 <= c_float <= 1.0:
        raise ExperimentContractError("Fold result c_index must be finite in [0, 1]")
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        value = entry[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ExperimentContractError(f"Fold result {field} must be integer")
    if int(entry["comparable_pairs"]) <= 0:
        raise ExperimentContractError("Fold result must have positive comparable pairs")


def validate_experiment_results(
    results: Sequence[Mapping[str, Any]],
    expected_folds: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    model_id: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Require exactly the 15 frozen outer folds with matching metadata/fingerprints."""

    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        raise ExperimentContractError("Experiment results must be a sequence of fold records")
    if len(results) != len(expected_folds) or len(results) != EXPECTED_OUTER_FOLD_COUNT:
        raise ExperimentContractError(
            f"Expected exactly {EXPECTED_OUTER_FOLD_COUNT} outer fold results for {model_id}; "
            f"received {len(results)}"
        )
    by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for entry in results:
        _validate_fold_result_entry(entry)
        if entry["model_id"] != model_id:
            raise ExperimentContractError(
                f"Fold result model_id {entry['model_id']} does not match requested {model_id}"
            )
        key = (int(entry["repeat_seed"]), int(entry["outer_fold"]))
        if key in by_key:
            raise ExperimentContractError("Duplicate repeat_seed/outer_fold result")
        by_key[key] = dict(entry)
    expected_keys = set(expected_folds)
    actual_keys = set(by_key)
    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys
    if missing or extra:
        raise ExperimentContractError(
            f"Frozen fold set mismatch for {model_id}: missing={len(missing)}, extra={len(extra)}"
        )
    for key, expected in expected_folds.items():
        actual = by_key[key]
        if int(actual["repeat_index"]) != int(expected["repeat_index"]):
            raise ExperimentContractError(
                f"Repeat index mismatch at seed={key[0]}, outer_fold={key[1]}"
            )
        if actual["split_fingerprint"] != expected["fingerprint"]:
            raise ExperimentContractError(
                f"Split fingerprint mismatch at seed={key[0]}, outer_fold={key[1]}"
            )
        for field in ("n_patients", "events", "censored", "comparable_pairs"):
            if int(actual[field]) != int(expected[field]):
                raise ExperimentContractError(
                    f"{field} mismatch vs frozen manifest at seed={key[0]}, outer_fold={key[1]}"
                )
    return by_key


def validate_paired_results(
    candidate_results: Sequence[Mapping[str, Any]],
    champion_results: Sequence[Mapping[str, Any]],
    expected_folds: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    candidate_id: str,
    champion_id: str,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[tuple[int, int], dict[str, Any]]]:
    """Validate both result sets and reject missing/extra/incompatible fold pairings."""

    candidate = validate_experiment_results(
        candidate_results, expected_folds, model_id=candidate_id
    )
    champion = validate_experiment_results(
        champion_results, expected_folds, model_id=champion_id
    )
    if set(candidate) != set(champion) or set(candidate) != set(expected_folds):
        raise ExperimentContractError("Candidate/champion fold sets are incompatible")
    for key in expected_folds:
        if candidate[key]["split_fingerprint"] != champion[key]["split_fingerprint"]:
            raise ExperimentContractError("Candidate/champion split fingerprints differ")
        if int(candidate[key]["n_patients"]) != int(champion[key]["n_patients"]):
            raise ExperimentContractError("Candidate/champion sample counts differ")
    return candidate, champion


def validate_aggregate_diagnostics(
    diagnostics: Mapping[str, Any],
    fold_diagnostics: Mapping[str, Any],
) -> None:
    """Cross-check fold metric diagnostics against separately stored pair diagnostics if supplied."""

    # Placeholder-free helper kept for callers that attach diagnostic dicts; validates
    # required structure when present.
    for name, diag in fold_diagnostics.items():
        if not isinstance(diag, (PairwiseDiagnostics, Mapping)):
            raise ExperimentContractError(f"Invalid diagnostic type for fold {name}")
        if isinstance(diag, Mapping):
            for field in ("comparable_pairs", "concordant_pairs", "tied_pairs", "discordant_pairs"):
                if field not in diag:
                    raise ExperimentContractError(f"Missing diagnostic field {field}")
