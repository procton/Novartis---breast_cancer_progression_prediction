from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from novartis_pfs.modeling.contracts import (
    ExperimentContractError,
    expected_folds_from_manifest,
    load_frozen_m3_manifest,
    validate_experiment_results,
    validate_paired_results,
    verify_frozen_m3_framework,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"
MANIFEST_PATH = REPO_ROOT / "reports" / "m3_fold_manifest.json"


@pytest.fixture(scope="module")
def frozen_manifest() -> dict:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    return load_frozen_m3_manifest(MANIFEST_PATH)


def _valid_results(expected_folds: dict, model_id: str = "B01") -> list[dict]:
    results = []
    for key, meta in sorted(expected_folds.items()):
        seed, fold = key
        results.append(
            {
                "model_id": model_id,
                "repeat_index": meta["repeat_index"],
                "repeat_seed": seed,
                "outer_fold": fold,
                "split_fingerprint": meta["fingerprint"],
                "n_patients": meta["n_patients"],
                "events": meta["events"],
                "censored": meta["censored"],
                "comparable_pairs": meta["comparable_pairs"],
                "c_index": 0.6,
            }
        )
    return results


def test_frozen_manifest_contract_and_framework_verification(frozen_manifest: dict) -> None:
    expected = expected_folds_from_manifest(frozen_manifest)
    assert len(expected) == 15
    assert {key[0] for key in expected} == {2027, 2028, 2029}
    for seed in (2027, 2028, 2029):
        assert {key[1] for key in expected if key[0] == seed} == {0, 1, 2, 3, 4}
    contract, bundle = verify_frozen_m3_framework(DATA_ROOT, CONFIG_PATH, MANIFEST_PATH)
    assert contract.m3_manifest_sha256
    assert contract.configuration_file_sha256
    assert len(contract.expected_folds) == 15
    assert bundle.manifest["split_fingerprints"] == frozen_manifest["split_fingerprints"]
    assert (
        bundle.confirmation.summary["fingerprint"]
        == frozen_manifest["confirmation_partition"]["fingerprint"]
    )
    assert len(bundle.repeats) == 3
    assert all(len(repeat.folds) == 5 for repeat in bundle.repeats)
    assert all(len(fold.inner_folds) == 3 for repeat in bundle.repeats for fold in repeat.folds)


def test_contract_rejects_tampered_manifest_or_config(frozen_manifest: dict, tmp_path: Path) -> None:
    tampered = copy.deepcopy(frozen_manifest)
    tampered["status"] = "draft"
    bad_path = tmp_path / "bad_status.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ExperimentContractError):
        load_frozen_m3_manifest(bad_path)

    tampered = copy.deepcopy(frozen_manifest)
    tampered["repeats"][0]["folds"] = tampered["repeats"][0]["folds"][:-1]
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ExperimentContractError):
        load_frozen_m3_manifest(bad_path)

    tampered = copy.deepcopy(frozen_manifest)
    tampered["split_fingerprints"]["outer_fold_sha256"].pop("2027:0")
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ExperimentContractError):
        expected_folds_from_manifest(tampered)

    # Config hash mismatch vs frozen manifest must fail.
    bad_config = tmp_path / "bad_config.json"
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["description"] = "tampered"
    bad_config.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ExperimentContractError):
        verify_frozen_m3_framework(DATA_ROOT, bad_config, MANIFEST_PATH)


def test_f02_validate_experiment_results_requires_exact_frozen_folds(
    frozen_manifest: dict,
) -> None:
    expected = expected_folds_from_manifest(frozen_manifest)
    results = _valid_results(expected)
    validated = validate_experiment_results(results, expected, model_id="B01")
    assert len(validated) == 15
    assert all(result["split_fingerprint"] in {m["fingerprint"] for m in expected.values()} for result in results)

    with pytest.raises(ExperimentContractError):
        validate_experiment_results(results[:-1], expected, model_id="B01")
    extra = results + [dict(results[0], outer_fold=99)]
    with pytest.raises(ExperimentContractError):
        validate_experiment_results(extra, expected, model_id="B01")
    duplicate = results[:-1] + [dict(results[0])]
    with pytest.raises(ExperimentContractError):
        validate_experiment_results(duplicate, expected, model_id="B01")

    wrong_fp = copy.deepcopy(results)
    wrong_fp[0]["split_fingerprint"] = "0" * 64
    with pytest.raises(ExperimentContractError):
        validate_experiment_results(wrong_fp, expected, model_id="B01")
    for field in ("n_patients", "events", "censored", "comparable_pairs"):
        wrong = copy.deepcopy(results)
        wrong[0][field] = int(wrong[0][field]) + 1
        with pytest.raises(ExperimentContractError):
            validate_experiment_results(wrong, expected, model_id="B01")
    wrong = copy.deepcopy(results)
    wrong[0]["model_id"] = "B02"
    with pytest.raises(ExperimentContractError):
        validate_experiment_results(wrong, expected, model_id="B01")
    for bad_c in (True, float("nan"), float("inf"), -0.1, 1.1, "0.5"):
        wrong = copy.deepcopy(results)
        wrong[0]["c_index"] = bad_c
        with pytest.raises(ExperimentContractError):
            validate_experiment_results(wrong, expected, model_id="B01")
    wrong = copy.deepcopy(results)
    wrong[0]["comparable_pairs"] = 0
    with pytest.raises(ExperimentContractError):
        validate_experiment_results(wrong, expected, model_id="B01")
    missing_field = copy.deepcopy(results)
    del missing_field[0]["events"]
    with pytest.raises(ExperimentContractError):
        validate_experiment_results(missing_field, expected, model_id="B01")


def test_f02_paired_validation_rejects_incompatible_folds(frozen_manifest: dict) -> None:
    expected = expected_folds_from_manifest(frozen_manifest)
    cand = _valid_results(expected, "B02")
    champ = _valid_results(expected, "B01")
    validated_c, validated_ch = validate_paired_results(
        cand, champ, expected, candidate_id="B02", champion_id="B01"
    )
    assert set(validated_c) == set(validated_ch) == set(expected)
    with pytest.raises(ExperimentContractError):
        validate_paired_results(
            cand[:-1], champ, expected, candidate_id="B02", champion_id="B01"
        )
    bad = copy.deepcopy(champ)
    bad[0]["split_fingerprint"] = "f" * 64
    with pytest.raises(ExperimentContractError):
        validate_paired_results(
            cand, bad, expected, candidate_id="B02", champion_id="B01"
        )
    bad = copy.deepcopy(champ)
    bad[0]["n_patients"] = int(bad[0]["n_patients"]) + 1
    with pytest.raises(ExperimentContractError):
        validate_paired_results(
            cand, bad, expected, candidate_id="B02", champion_id="B01"
        )
