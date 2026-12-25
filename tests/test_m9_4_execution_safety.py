from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from novartis_pfs.m9_4.config import (
    M94_AUTH_FLAG,
    M94_AUTH_REFERENCE,
    M94_CHALLENGER_ID,
    M94_CTRL_ID,
    M94_FROZEN_SCENARIOS,
    M94_LOCKED_SHA_ENV,
    M94_PANEL_IDS,
    M94_SCHEDULE_SCENARIOS,
    canonical_json,
    load_m9_4_config,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m9_4.evaluation import (
    M94ConfirmationAccessError,
    execute_confirmation_evaluation,
    load_verified_prediction_artifact,
    run_confirmation_evaluation_state_machine,
)
from novartis_pfs.m9_4.support import evaluate_predictions_on_targets

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m9_4_confirmation_protocol.json"
M3_CONFIG = json.loads((REPO_ROOT / "configs" / "m3_validation.json").read_text(encoding="utf-8"))
CFG, CFG_SHA, _SPECS = load_m9_4_config(CONFIG_PATH)
N = 172
IDS = [f"{i + 1:016x}" for i in range(N)]
IDS_SHA = sha256_text("\n".join(IDS) + "\n")
EVENTS = np.array([1] * 91 + [0] * 81, dtype=int)
# Distinct observed times (>99) preserving event/censored distinction.
TIMES = np.concatenate([100.0 + 10.0 * np.arange(91), 1005.0 + 10.0 * np.arange(81)])
STRESS_KEYS = [
    "clean",
    *[f"frozen__{s}" for s in M94_FROZEN_SCENARIOS],
    *[f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS],
]
AUTH_ENV = {
    M94_AUTH_FLAG: "1",
    M94_AUTH_REFERENCE: "owner-auth-hotfix-test",
    M94_LOCKED_SHA_ENV: CFG_SHA,
}
PROTOCOL_SHAS = {"protocol_config_sha256": CFG_SHA}


def _make_predictions(seed: int = 23) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    base = (1.0 / TIMES) + rng.normal(0.0, 0.02, size=N)
    scaled = np.clip((base - base.min()) / (base.max() - base.min()), 0.0, 1.0)
    preds: dict[str, dict[str, np.ndarray]] = {}
    for cid, shift in ((M94_CTRL_ID, 0.0), (M94_CHALLENGER_ID, 0.01)):
        arr = np.clip(scaled + shift, 0.0, 1.0)
        preds[cid] = {case_key: arr.copy() for case_key in STRESS_KEYS}
    return preds


def _payload(preds: dict[str, dict[str, np.ndarray]]) -> dict:
    return {"patient_ids": list(IDS), "predictions": preds, "metadata": {"synthetic_fixture_only": True}}


def _targets() -> dict:
    return {
        "patient_ids": list(IDS),
        "events": EVENTS.copy(),
        "times": TIMES.copy(),
        "target_ids_sha256": IDS_SHA,
        "n_patients": N,
        "events_count": 91,
        "censored_count": 81,
        "opened_after_prediction_freeze": True,
    }


def _target_loader(call_log: list | None = None, *, fail: bool = False, mutate: dict | None = None, marker_check_path: Path | None = None):
    def _load(confirm_ids, ids_sha):
        if call_log is not None:
            call_log.append("target_loader")
        assert list(confirm_ids) == IDS and ids_sha == IDS_SHA
        if marker_check_path is not None:
            assert marker_check_path.is_file(), "access-intent marker must exist before target loader"
            marker = json.loads(marker_check_path.read_text(encoding="utf-8"))
            assert marker["schema_version"] == "m9-4-confirmation-access-intent-v1"
            assert marker["access_intent_persisted_before_target_loader"] is True
            assert marker["confirmation_partition_access_intent"] is True
        if mutate is not None:
            # Mutate the in-memory prediction factory result after freezing to prove disk-frozen scoring authority.
            replacement = np.linspace(0.0, 1.0, N)[::-1]
            for cid in M94_PANEL_IDS:
                for key in STRESS_KEYS:
                    mutate["preds"][cid][key][:] = replacement
        if fail:
            raise RuntimeError("simulated target-loader failure after access-intent persistence")
        return _targets()
    return _load


def _primary(
    *,
    out_root: Path,
    reports_dir: Path,
    preds: dict | None = None,
    target_loader=None,
    cfg: dict | None = None,
    test_only_root: bool = True,
    factory_log: list | None = None,
    verify_only: bool = False,
    config_sha: str = CFG_SHA,
):
    config = CFG if cfg is None else cfg
    if preds is None:
        preds = _make_predictions()

    def factory():
        if factory_log is not None:
            factory_log.append("prediction_factory")
        return _payload(preds)

    loader = _target_loader() if target_loader is None else target_loader
    return run_confirmation_evaluation_state_machine(
        config=config,
        config_sha=config_sha,
        protocol_shas=PROTOCOL_SHAS,
        prediction_factory=factory,
        target_loader=loader,
        output_root=out_root,
        reports_dir=reports_dir,
        m3_config=M3_CONFIG,
        authorization_env=AUTH_ENV,
        expected_protocol_sha256=config_sha,
        verify_only=verify_only,
        test_only_root=test_only_root,
    )


def test_target_loader_failure_after_access_intent_marker_persists_and_blocks_rerun() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_intent_fail_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        log: list = []
        out = out_root

        def failing_loader(confirm_ids, ids_sha):
            log.append("target_loader_entered")
            marker_path = out / "confirmation_access_marker.json"
            assert marker_path.is_file(), "exclusive persistent intent marker must precede target loader"
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            assert marker["access_intent_persisted_before_target_loader"] is True
            assert marker["access_intent_persistent_on_failure"] is True
            assert marker["artifact_checksum_sha256"] == sha256_text(canonical_json({k: v for k, v in marker.items() if k != "artifact_checksum_sha256"}))
            assert (out / "predictions" / "confirmation_predictions.npz").is_file()
            assert (out / "predictions" / "confirmation_predictions_manifest.json").is_file()
            raise RuntimeError("simulated target failure after intent")

        with pytest.raises(RuntimeError, match="simulated target failure"):
            _primary(out_root=out_root, reports_dir=reports_dir, target_loader=failing_loader)
        assert log == ["target_loader_entered"]
        assert (out_root / "confirmation_access_marker.json").is_file()
        assert not (out_root / "evaluation_receipt.json").exists()
        assert not (reports_dir / "m9_4_confirmation_evaluation.json").exists()
        assert not (out_root / "evaluation_execution.lock").exists()
        marker_sha = sha256_file(out_root / "confirmation_access_marker.json")
        # No new primary evaluation may start while intent marker exists, even without receipt.
        factory_log: list = []
        target_log: list = []
        with pytest.raises(M94ConfirmationAccessError):
            _primary(
                out_root=out_root,
                reports_dir=reports_dir,
                target_loader=_target_loader(target_log),
                factory_log=factory_log,
            )
        assert factory_log == [] and target_log == []
        assert sha256_file(out_root / "confirmation_access_marker.json") == marker_sha
        # Verify-only refuses absent completed receipt before factory or target loading.
        with pytest.raises(M94ConfirmationAccessError):
            _primary(
                out_root=out_root,
                reports_dir=reports_dir,
                target_loader=_target_loader(target_log),
                factory_log=factory_log,
                verify_only=True,
            )
        assert factory_log == [] and target_log == []


def test_interrupted_scoring_or_reporting_persists_marker_and_blocks_primary(monkeypatch) -> None:
    cases = ("scoring", "reporting")
    for mode in cases:
        with tempfile.TemporaryDirectory(prefix=f"m94_interrupt_{mode}_", dir="/tmp/opencode") as tmp:
            tmp_path = Path(tmp)
            out_root = tmp_path / "exec"
            reports_dir = tmp_path / "reports"
            with monkeypatch.context() as m:
                if mode == "scoring":
                    import novartis_pfs.m9_4.evaluation as ev

                    def _fail(*_args, **_kwargs):
                        raise RuntimeError("simulated scoring interruption")

                    m.setattr(ev, "_score_verified_frozen_predictions", _fail)
                else:
                    import novartis_pfs.m9_4.evaluation as ev

                    def _fail(*_args, **_kwargs):
                        raise RuntimeError("simulated reporting interruption")

                    m.setattr(ev, "_write_evaluation_reports", _fail)
                with pytest.raises(RuntimeError, match="simulated"):
                    _primary(out_root=out_root, reports_dir=reports_dir)
            assert (out_root / "confirmation_access_marker.json").is_file()
            assert not (out_root / "evaluation_receipt.json").exists()
            assert not (out_root / "evaluation_execution.lock").exists()
            factory_log: list = []
            target_log: list = []
            with pytest.raises(M94ConfirmationAccessError):
                _primary(out_root=out_root, reports_dir=reports_dir, target_loader=_target_loader(target_log), factory_log=factory_log)
            assert factory_log == [] and target_log == []
            with pytest.raises(M94ConfirmationAccessError):
                _primary(out_root=out_root, reports_dir=reports_dir, verify_only=True, target_loader=_target_loader(target_log), factory_log=factory_log)
            assert factory_log == [] and target_log == []


def test_concurrent_primary_execution_lock_rejection() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_lock_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        out_root.mkdir(parents=True, exist_ok=True)
        lock_path = out_root / "evaluation_execution.lock"
        fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.write(fd, b"{\"pid\": 999999}\n")
        os.close(fd)
        factory_log: list = []
        target_log: list = []
        with pytest.raises(M94ConfirmationAccessError, match="lock"):
            _primary(out_root=out_root, reports_dir=reports_dir, factory_log=factory_log, target_loader=_target_loader(target_log))
        assert factory_log == [] and target_log == []
        assert not (out_root / "confirmation_access_marker.json").exists()
        assert lock_path.exists()
        # Completed execution releases lock; a fake concurrent lock also blocks verify-only.
        with tempfile.TemporaryDirectory(prefix="m94_lock2_", dir="/tmp/opencode") as tmp2:
            t2 = Path(tmp2)
            out2 = t2 / "exec"
            rep2 = t2 / "reports"
            _primary(out_root=out2, reports_dir=rep2)
            assert not (out2 / "evaluation_execution.lock").exists()
            fd = os.open(str(out2 / "evaluation_execution.lock"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            os.close(fd)
            verify_log: list = []
            with pytest.raises(M94ConfirmationAccessError):
                _primary(out_root=out2, reports_dir=rep2, verify_only=True, factory_log=verify_log)
            assert verify_log == []


def test_verify_only_refuses_without_valid_completed_receipt_and_never_falls_through() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_verify_refuse_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        factory_log: list = []
        target_log: list = []
        # No receipt/marker at all.
        with pytest.raises(M94ConfirmationAccessError, match="completed evaluation receipt"):
            _primary(out_root=out_root, reports_dir=reports_dir, verify_only=True, factory_log=factory_log, target_loader=_target_loader(target_log))
        assert factory_log == [] and target_log == []
        assert not out_root.exists()
        # Marker exists but no receipt (e.g., interrupted/failed primary).
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "confirmation_access_marker.json").write_text("{\"marker\": \"partial\"}\n", encoding="utf-8")
        with pytest.raises(M94ConfirmationAccessError):
            _primary(out_root=out_root, reports_dir=reports_dir, verify_only=True, factory_log=factory_log, target_loader=_target_loader(target_log))
        assert factory_log == [] and target_log == []
        # Valid completed run then tampered receipt -> refusal before factory/target.
        with tempfile.TemporaryDirectory(prefix="m94_verify_bad_", dir="/tmp/opencode") as tmp2:
            t2 = Path(tmp2)
            out2 = t2 / "exec"
            rep2 = t2 / "reports"
            _primary(out_root=out2, reports_dir=rep2)
            receipt_path = out2 / "evaluation_receipt.json"
            good = receipt_path.read_text(encoding="utf-8")
            bad = json.loads(good)
            bad["scoring_payload_sha256"] = "0" * 64
            receipt_path.write_text(json.dumps(bad, sort_keys=True), encoding="utf-8")
            factory_log2: list = []
            target_log2: list = []
            with pytest.raises(M94ConfirmationAccessError):
                _primary(out_root=out2, reports_dir=rep2, verify_only=True, factory_log=factory_log2, target_loader=_target_loader(target_log2))
            assert factory_log2 == [] and target_log2 == []
            receipt_path.write_text(good, encoding="utf-8")


def test_reproduction_uses_isolated_temp_and_never_modifies_original_artifacts() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_repro_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        primary = _primary(out_root=out_root, reports_dir=reports_dir)
        receipt = primary["receipt"]
        original_paths = [
            out_root / "predictions" / "confirmation_predictions.npz",
            out_root / "predictions" / "confirmation_predictions_manifest.json",
            out_root / "confirmation_access_marker.json",
            out_root / "evaluation_receipt.json",
            reports_dir / "m9_4_confirmation_evaluation.json",
            reports_dir / "M9_4B_confirmation_evaluation.md",
        ]
        before_hashes = {str(p): sha256_file(p) for p in original_paths}
        before_out_files = sorted(p.name for p in out_root.iterdir())
        before_report_files = sorted(p.name for p in reports_dir.iterdir())
        # Successful exact reproduction in isolated temp.
        verify = _primary(out_root=out_root, reports_dir=reports_dir, verify_only=True)
        assert verify["status"] == "VERIFIED_EXACT_REPRODUCTION"
        assert verify["original_artifacts_unmodified"] is True
        assert verify["original_artifact_hashes_verified_before_and_after"] is True
        assert verify["reproduction_location"] == "isolated_temporary_directory_removed"
        assert {str(p): sha256_file(p) for p in original_paths} == before_hashes
        assert sorted(p.name for p in out_root.iterdir()) == before_out_files
        assert sorted(p.name for p in reports_dir.iterdir()) == before_report_files
        assert json.loads((out_root / "evaluation_receipt.json").read_text(encoding="utf-8")) == receipt
        # Modified reproduction predictions reject while originals remain untouched.
        modified_preds = _make_predictions(seed=23)
        modified_preds[M94_CHALLENGER_ID]["clean"] = np.clip(modified_preds[M94_CHALLENGER_ID]["clean"] + 0.03, 0.0, 1.0)
        with pytest.raises(M94ConfirmationAccessError):
            _primary(out_root=out_root, reports_dir=reports_dir, verify_only=True, preds=modified_preds)
        assert {str(p): sha256_file(p) for p in original_paths} == before_hashes
        assert sorted(p.name for p in out_root.iterdir()) == before_out_files
        assert sorted(p.name for p in reports_dir.iterdir()) == before_report_files


def test_alternative_output_root_bypass_rejected_and_canonical_marker_enforced() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_canonical_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        cfg = copy.deepcopy(CFG)
        canonical_root = tmp_path / "canonical_execution"
        canonical_marker = canonical_root / "confirmation_access_marker.json"
        canonical_receipt = canonical_root / "evaluation_receipt.json"
        cfg["irreversible_access_safeguards"]["prediction_artifact_root"] = str(canonical_root)
        cfg["irreversible_access_safeguards"]["access_marker_path"] = str(canonical_marker)
        cfg["irreversible_access_safeguards"]["receipt_path"] = str(canonical_receipt)
        cfg["expected_m9_4b_reports"] = {
            "evaluation_json": str(tmp_path / "reports" / "m9_4_confirmation_evaluation.json"),
            "evaluation_markdown": str(tmp_path / "reports" / "M9_4B_confirmation_evaluation.md"),
        }
        reports_dir = tmp_path / "reports"
        # Canonical production path succeeds with explicit test_only_root=False.
        primary = _primary(out_root=canonical_root, reports_dir=reports_dir, cfg=cfg, test_only_root=False)
        assert canonical_marker.is_file() and canonical_receipt.is_file()
        assert primary["receipt"]["protocol_config_sha256"] == CFG_SHA
        # Configurable alternate output root in production mode is refused before any factory/target.
        alt_factory: list = []
        alt_target: list = []
        with pytest.raises(M94ConfirmationAccessError, match="canonical"):
            _primary(
                out_root=tmp_path / "alternate", reports_dir=reports_dir, cfg=cfg,
                test_only_root=False, factory_log=alt_factory, target_loader=_target_loader(alt_target),
            )
        assert alt_factory == [] and alt_target == []
        assert not (tmp_path / "alternate").exists()
        # Explicit test-only root inside canonical production root is rejected as not isolated.
        with pytest.raises(M94ConfirmationAccessError, match="isolated"):
            _primary(
                out_root=canonical_root / "test_child", reports_dir=reports_dir, cfg=cfg,
                test_only_root=True, factory_log=alt_factory, target_loader=_target_loader(alt_target),
            )
        assert alt_factory == [] and alt_target == []
        # Production wrapper also refuses noncanonical output/reports roots before model work.
        ctx = SimpleNamespace(config=cfg, config_sha=CFG_SHA, m3_config=M3_CONFIG)
        with pytest.raises(M94ConfirmationAccessError, match="non-canonical output root"):
            execute_confirmation_evaluation(
                ctx, authorization_env=AUTH_ENV, expected_protocol_sha256=CFG_SHA,
                output_root=tmp_path / "alternate", reports_dir=reports_dir,
            )
        with pytest.raises(M94ConfirmationAccessError, match="non-canonical aggregate report"):
            execute_confirmation_evaluation(
                ctx, authorization_env=AUTH_ENV, expected_protocol_sha256=CFG_SHA,
                output_root=canonical_root, reports_dir=tmp_path / "alternate_reports",
            )
        # Verify-only at canonical path still works with canonical marker/receipt.
        assert _primary(out_root=canonical_root, reports_dir=reports_dir, cfg=cfg, test_only_root=False, verify_only=True)["status"] == "VERIFIED_EXACT_REPRODUCTION"


def test_scoring_uses_verified_frozen_disk_arrays_and_patient_alignment() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_frozen_authority_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        preds = _make_predictions(seed=31)
        original_copy = copy.deepcopy(preds)
        mutate_ref = {"preds": preds}
        loader = _target_loader(mutate=mutate_ref, marker_check_path=out_root / "confirmation_access_marker.json")
        result = _primary(out_root=out_root, reports_dir=reports_dir, preds=preds, target_loader=loader)
        receipt = result["receipt"]
        # In-memory arrays are mutated by target loader; frozen disk arrays remain original.
        replacement = np.linspace(0.0, 1.0, N)[::-1]
        assert np.allclose(preds[M94_CTRL_ID]["clean"], replacement)
        assert np.allclose(preds[M94_CHALLENGER_ID]["clean"], replacement)
        expected_scoring = evaluate_predictions_on_targets(
            model_predictions=original_copy,
            patient_ids=IDS,
            events=EVENTS,
            times=TIMES,
            m3_config=M3_CONFIG,
            protocol_shas=PROTOCOL_SHAS,
            config=CFG,
        )
        assert canonical_json(result["scoring"]) == canonical_json(expected_scoring)
        assert receipt["scoring_payload_sha256"] == sha256_text(canonical_json(expected_scoring))
        mutated_scoring = evaluate_predictions_on_targets(
            model_predictions=preds,
            patient_ids=IDS,
            events=EVENTS,
            times=TIMES,
            m3_config=M3_CONFIG,
            protocol_shas=PROTOCOL_SHAS,
            config=CFG,
        )
        assert canonical_json(mutated_scoring) != canonical_json(expected_scoring)
        verified = load_verified_prediction_artifact(
            {
                "npz_path": out_root / "predictions" / "confirmation_predictions.npz",
                "manifest_path": out_root / "predictions" / "confirmation_predictions_manifest.json",
            },
            expected_protocol_sha256=CFG_SHA,
        )
        assert verified["ids"] == IDS
        assert np.array_equal(verified["predictions"][M94_CTRL_ID]["clean"], original_copy[M94_CTRL_ID]["clean"])
        assert np.array_equal(verified["predictions"][M94_CHALLENGER_ID]["clean"], original_copy[M94_CHALLENGER_ID]["clean"])
        assert verified["metadata"]["patient_ids_sha256"] == IDS_SHA
        assert np.array_equal(verified["arrays"]["clean__CTRL_K03"], original_copy[M94_CTRL_ID]["clean"])
        # Tampered frozen patient alignment is rejected on load.
        npz_path = out_root / "predictions" / "confirmation_predictions.npz"
        with np.load(npz_path, allow_pickle=False) as z:
            payload = {k: np.asarray(z[k]).copy() for k in z.files}
        payload["__patient_ids__"] = payload["__patient_ids__"][::-1].copy()
        np.savez_compressed(npz_path, **payload)
        meta_path = out_root / "predictions" / "confirmation_predictions_manifest.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["predictions_npz_sha256"] = sha256_file(npz_path)
        meta["artifact_checksum_sha256"] = sha256_text(canonical_json({k: v for k, v in meta.items() if k != "artifact_checksum_sha256"}))
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(M94ConfirmationAccessError):
            load_verified_prediction_artifact(
                {"npz_path": npz_path, "manifest_path": meta_path},
                expected_protocol_sha256=CFG_SHA,
            )


def test_verify_only_target_loader_failure_keeps_originals_unchanged() -> None:
    with tempfile.TemporaryDirectory(prefix="m94_verify_fail_", dir="/tmp/opencode") as tmp:
        tmp_path = Path(tmp)
        out_root = tmp_path / "exec"
        reports_dir = tmp_path / "reports"
        _primary(out_root=out_root, reports_dir=reports_dir)
        paths = [
            out_root / "predictions" / "confirmation_predictions.npz",
            out_root / "predictions" / "confirmation_predictions_manifest.json",
            out_root / "confirmation_access_marker.json",
            out_root / "evaluation_receipt.json",
            reports_dir / "m9_4_confirmation_evaluation.json",
            reports_dir / "M9_4B_confirmation_evaluation.md",
        ]
        before = {str(p): sha256_file(p) for p in paths}

        def failing_loader(confirm_ids, ids_sha):
            raise RuntimeError("verify reproduction target loader failure")

        with pytest.raises(RuntimeError, match="verify reproduction"):
            _primary(out_root=out_root, reports_dir=reports_dir, verify_only=True, target_loader=failing_loader)
        assert {str(p): sha256_file(p) for p in paths} == before
