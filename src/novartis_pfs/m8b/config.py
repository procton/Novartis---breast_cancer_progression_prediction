"""M8B.1 GPU-first research configuration contract."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

M8B_CONFIG_SCHEMA = "m8b-gpu-research-config-v1"
M8B_STARTING_CHECKPOINT = "d4d9b300bf73448ab7defeb9762c6d48b1520081"
M8B_K03_CONFIG_SHA256 = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
M8B_M3_CONFIG_SHA256 = "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
M8B_M3_MANIFEST_SHA256 = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
M8B_ROBUSTNESS_PROTOCOL_SHA256 = "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d"
M8B_K03_CLEAN_PRIMARY = 0.6499275292421289
M8B_K03_WORST_STRESSED = 0.6422227588859797
M8B_K03_MEAN_STRESSED = 0.647185483631395

SUPPORTED_MODEL_KINDS = (
    "mitra_zero_shot",
    "mitra_finetune",
    "mitra_ensemble",
    "tabicl_zero_shot",
    "tabicl_finetune",
    "native_discrete_time",
    "catboost_cox",
    "catboost_survival_aft",
    "random_survival_forest",
    "extra_survival_trees",
)
GPU_MODEL_KINDS = (
    "mitra_zero_shot",
    "mitra_finetune",
    "mitra_ensemble",
    "tabicl_zero_shot",
    "tabicl_finetune",
    "native_discrete_time",
)
CPU_MODEL_KINDS = (
    "catboost_cox",
    "catboost_survival_aft",
    "random_survival_forest",
    "extra_survival_trees",
)
GPU_FAMILIES = ("mitra_v2", "tabicl_v2", "native_censoring_survival")
EXCLUDED_MITRA_ZERO_SHOT_CANDIDATE_IDS = (
    "MITRA_V2_ZEROSHOT_RMST730_COMPACT",
    "MITRA_V2_ZEROSHOT_RMST730_TRANSFER",
    "MITRA_V2_ENSEMBLE_ZS_BAGGED_RMST730_COMPACT",
)
ACTIVE_REQUIRED_MODEL_KINDS = (
    "mitra_finetune",
    "tabicl_zero_shot",
    "tabicl_finetune",
    "native_discrete_time",
    "catboost_cox",
    "catboost_survival_aft",
    "random_survival_forest",
    "extra_survival_trees",
)
CPU_FAMILIES = (
    "cpu_catboost_cox",
    "cpu_catboost_aft",
    "cpu_survival_forest",
)
BLOCKED_FAMILIES = (
    "tabpfn_3_5",
    "tabpfn_3_5_fast",
    "tabpfn_v2_fallback",
    "tabfm",
    "tabdpt",
)
ALLOWED_HORIZONS = (365, 730, 1095)
M8B_RUNTIME_PROFILE_ID = "m8b-kaggle-native-python313-torch211-cu130-v1"
M8B_RUNTIME_PROFILE_VERSION = "1.0"
REQUIRED_NATIVE_GPU_DEPENDENCIES = {
    "numpy": "2.1.3",
    "pandas": "2.3.3",
    "scipy": "1.16.3",
    "scikit-learn": "1.6.1",
    "torch": "2.11.0+cu130",
}
REQUIRED_ADDITIONAL_GPU_DEPENDENCIES = {
    "mitra-finetune": "0.3.0",
    "autogluon.tabular": "1.6.4",
    "tabarena": "0.1.0",
    "tabicl": "2.2.1",
    "lifelines": "0.30.3",
}
REQUIRED_GPU_DEPENDENCIES = {
    **REQUIRED_NATIVE_GPU_DEPENDENCIES,
    **REQUIRED_ADDITIONAL_GPU_DEPENDENCIES,
}
M8B_KAGGLE_ADDITIONAL_DEPENDENCIES = (
    "mitra-finetune==0.3.0",
    "autogluon.tabular[mitra]==1.6.4",
    "tabarena==0.1.0",
    "tabicl==2.2.1",
    "lifelines==0.30.3",
)
# Backwards-compatible alias: semantically these are the additional dependencies only.
M8B_KAGGLE_INSTALL_DEPENDENCIES = M8B_KAGGLE_ADDITIONAL_DEPENDENCIES
M8B_NATIVE_PACKAGE_NAMES_PROTECTED = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
)
M8B_REQUIRED_IMPORT_MODULES = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "torch",
    "mitra_finetune",
    "autogluon",
    "autogluon.tabular",
    "tabarena",
    "tabicl",
    "lifelines",
)
REQUIRED_MODULE_VERSION_PROBES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "torch": "torch",
    "mitra-finetune": "mitra_finetune",
    "autogluon.tabular": "autogluon.tabular",
    "tabarena": "tabarena",
    "tabicl": "tabicl",
    "lifelines": "lifelines",
}
M8B_MODULES_WITHOUT_EXPOSED_VERSION = ("tabarena", "tabicl")
M8B_TORCH_CUDA_BUILD_POLICY = {
    "package": "torch",
    "base_version": "2.11.0",
    "local_version_suffix": "+cu130",
    "expected_version": "2.11.0+cu130",
    "cuda_runtime_version": "13.0",
    "allow_base_version_without_suffix": False,
    "allow_silent_suffix_stripping": False,
    "requires_cuda_gpu_tensor_execution": True,
    "requires_bf16": False,
    "requires_flash_attention": False,
    "comparison_rule": "Explicit PEP 440 local CUDA build suffix +cu130 required with exact base 2.11.0 for both installed distribution metadata and imported torch.__version__; mismatches raise distinct actionable errors; no silent stripping or substitution.",
}
M8B_TARGET_GPU_HARDWARE = {
    "name": "NVIDIA Tesla T4",
    "minimum_compute_capability": [7, 5],
    "typical_memory_bytes": 17179869184,
    "recommended_memory_bytes": 17179869184,
    "requires_bf16": False,
    "requires_flash_attention": False,
    "compatibility_note": "Profile verified for Tesla T4 (sm_75, 16 GiB) without requiring BF16 or FlashAttention; GPU-dependent adapters keep optional fallbacks.",
}
M8B_FRESH_PROCESS_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}
M8B_LOCAL_RESEARCH_ENVIRONMENT_PRESERVED = {
    "description": "Existing accepted local project .venv remains unchanged and is not the Kaggle GPU runtime profile.",
    "python_executable": ".venv/bin/python",
    "python_version": "3.13.7",
    "packages": {
        "numpy": "2.5.5",
        "pandas": "2.3.3",
        "scipy": "1.18.1",
        "lifelines": "0.30.3",
        "pytest": "9.2.0",
    },
    "preserved_unchanged": True,
    "not_a_kaggle_runtime_profile": True,
}
M8B_NATIVE_WHEEL_METADATA_PINS = {
    "numpy": "2.1.3",
    "pandas": "2.3.3",
    "scipy": "1.16.3",
    "scikit-learn": "1.6.1",
    "torch": "2.11.0+cu130",
}
REQUIRED_ASSET_PINS = {
    "mitra_v2": {
        "filename": "model.safetensors",
        "sha256": "8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c",
        "size_bytes": 306776952,
        "config_sha256": "f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6",
        "license": "Apache-2.0",
    },
    "tabicl_v2": {
        "filename": "tabicl-regressor-v2-20260212.ckpt",
        "sha256": "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
        "size_bytes": 114324594,
        "license": "BSD-3-Clause",
    },
}
BLOCKED_ASSET_PINS = {
    "tabpfn_3_5": {
        "tabpfn-v3.5-20260909.safetensors": (
            "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3",
            876027932,
        ),
        "tabpfn-v3.5-fast-20260909.safetensors": (
            "14e0b81285bca7a6d1ef121169f27f651f76dff49cad6c0b8779d5c836018550",
            334181708,
        ),
    },
    "tabpfn_v2_fallback": {
        "tabpfn-v2-regressor-v2_default.ckpt": (
            "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736",
            44390977,
        )
    },
    "tabfm": {
        "regression/model.safetensors": (
            "6b75cf04d5ace29209dde0106c7969233fda9808983a145b3a742aaee0903d0e",
            824695714,
        )
    },
    "tabdpt": {
        "tabdpt1_3.safetensors": (
            "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb",
            252233296,
        )
    },
}


class M8BConfigError(RuntimeError):
    """Invalid M8B.1 research configuration contract."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_m8b_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = json.loads(json.dumps(config_or_path))
        config_sha = sha256_bytes(canonical_json(config).encode("utf-8"))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M8BConfigError(f"M8B configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise M8BConfigError("M8B configuration is not valid UTF-8 JSON") from exc
    if not isinstance(config, dict):
        raise M8BConfigError("M8B configuration must be a JSON object")
    if config.get("schema_version") != M8B_CONFIG_SCHEMA:
        raise M8BConfigError("M8B configuration schema_version mismatch")
    if config.get("starting_checkpoint") != M8B_STARTING_CHECKPOINT:
        raise M8BConfigError("M8B starting_checkpoint mismatch")
    if config.get("milestone") != "M8B.1":
        raise M8BConfigError("M8B milestone must be M8B.1")
    for key in (
        "scope", "owner_reported_external_evaluation", "k03_reference", "validation",
        "preprocessing", "feature_representations", "pseudo_observation_adaptation",
        "model_compliance", "asset_pins", "candidates", "blocked_candidate_configurations",
        "excluded_candidate_configurations", "mitra_zero_shot_investigation",
        "gpu_runtime", "gpu_runtime_dependencies", "campaign_priority_order",
        "result_bundle", "notebooks", "reports",
    ):
        if key not in config:
            raise M8BConfigError(f"M8B configuration missing key: {key}")
    if "K03 reference" not in str(config["scope"]) and "K03" not in str(config["scope"]):
        raise M8BConfigError("M8B configuration must document K03 reference preservation")
    ext = config["owner_reported_external_evaluation"]
    if ext.get("status") != "supplementary_external_evidence_only_not_tuning_oracle":
        raise M8BConfigError("Owner-reported external evidence must remain supplementary only")
    if ext.get("k03_public_score") != 0.7 or ext.get("k03_public_leaderboard_position") != 2068:
        raise M8BConfigError("K03 Owner-reported external evidence mismatch")
    k03 = config["k03_reference"]
    if k03.get("candidate_id") != "ENS_K02_XGBCOX_RANK":
        raise M8BConfigError("K03 reference candidate_id mismatch")
    if k03.get("config_sha256") != M8B_K03_CONFIG_SHA256:
        raise M8BConfigError("K03 locked config SHA-256 mismatch")
    if abs(float(k03.get("clean_primary_c_index_reference", -1)) - 0.649927529242) > 1e-12:
        raise M8BConfigError("K03 clean primary reference mismatch")
    if abs(float(k03.get("worst_stressed_c_index_reference", -1)) - 0.642222758886) > 1e-12:
        raise M8BConfigError("K03 worst stressed reference mismatch")
    if abs(float(k03.get("mean_stressed_c_index_reference", -1)) - 0.647185483631) > 1e-12:
        raise M8BConfigError("K03 mean stressed reference mismatch")
    if k03.get("notebook_sha256") != "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421":
        raise M8BConfigError("K03 notebook SHA-256 mismatch")

    val = config["validation"]
    if val.get("m3_config_sha256") != M8B_M3_CONFIG_SHA256:
        raise M8BConfigError("M3 config SHA-256 mismatch")
    if val.get("m3_manifest_sha256") != M8B_M3_MANIFEST_SHA256:
        raise M8BConfigError("M3 manifest SHA-256 mismatch")
    if val.get("m3_robustness_protocol_sha256") != M8B_ROBUSTNESS_PROTOCOL_SHA256:
        raise M8BConfigError("M3 robustness protocol SHA-256 mismatch")
    if int(val.get("development_partition_size", -1)) != 974:
        raise M8BConfigError("M3 development partition must remain 974")
    if int(val.get("confirmation_partition_size", -1)) != 172:
        raise M8BConfigError("M3 confirmation partition must remain 172")
    if len(val.get("outer_fold_sha256", {})) != 15:
        raise M8BConfigError("M8B must lock all 15 frozen outer fold fingerprints")
    if val.get("confirmation_partition_used_for_modeling") is not False:
        raise M8BConfigError("Confirmation partition must remain untouched")
    if val.get("test_data_access_prohibited") is not True:
        raise M8BConfigError("Test data access must be explicitly prohibited")
    sb = val["stage_b"]
    if int(sb.get("repeat_seed", -1)) != 2027 or list(sb.get("outer_folds", [])) != [0, 1, 2, 3, 4]:
        raise M8BConfigError("Stage B must use frozen repeat 2027 folds 0-4")
    sc = val["stage_c"]
    if list(sc.get("repeat_seeds", [])) != [2027, 2028, 2029] or int(sc.get("total_folds", -1)) != 15:
        raise M8BConfigError("Stage C must use all 15 frozen folds")
    sd = val["stage_d"]
    expected_scenarios = [
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
        "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
        "S05e_prior_history_absent", "S03_input_ablation", "K01_S_ECOG_DROPOUT",
        "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    ]
    if list(sd.get("scenarios", [])) != expected_scenarios or int(sd.get("scenario_count", -1)) != 13:
        raise M8BConfigError("Stage D must lock all 13 frozen scenarios")
    if sd.get("outcomes_unchanged") is not True or sd.get("preprocessing_refit_on_stress") is not False:
        raise M8BConfigError("Stage D robustness contract mismatch")
    if sd.get("clean_fitted_pipeline_reused") is not True:
        raise M8BConfigError("Stage D must reuse clean-fitted pipelines")
    if sd.get("paired_bootstrap_B") != 2000 or sd.get("paired_bootstrap_seed") != 3201:
        raise M8BConfigError("Stage D paired bootstrap protocol mismatch")
    if sd.get("training_reference_cross_fitting_queries_use_own_outcomes") is not False:
        raise M8BConfigError("Training reference cross-fitting must never use query's own outcome")

    pseudo = config["pseudo_observation_adaptation"]
    if pseudo.get("horizons_days") != [365, 730, 1095] or int(pseudo.get("primary_horizon_days", -1)) != 730:
        raise M8BConfigError("M8B pseudo horizons mismatch")
    if pseudo.get("prioritized_horizons_days") != [730, 1095, 365]:
        raise M8BConfigError("M8B prioritized horizons mismatch")
    if "never clip" not in str(pseudo.get("clipping", "")):
        raise M8BConfigError("Pseudo-observation clipping policy must forbid clipping")
    if pseudo.get("support_policy", {}).get("min_at_risk_at_horizon") != 50 or pseudo.get("support_policy", {}).get("min_observed_events_at_or_before_horizon") != 20:
        raise M8BConfigError("Frozen pseudo-observation support policy mismatch")
    ipcw = pseudo.get("ipcw_alternative", {})
    if ipcw.get("adopted_as_default") is not False:
        raise M8BConfigError("IPCW alternative must remain investigated/not adopted by default")
    for key in ("cross_fitting", "positivity", "weight_stabilization", "integration_convention", "extreme_target_behavior"):
        if not str(ipcw.get(key, "")).strip():
            raise M8BConfigError(f"IPCW investigation documentation missing key: {key}")

    reps = config["feature_representations"]
    for required in ("compact_encoded", "transfer_encoded", "transfer_blocks"):
        if required not in reps:
            raise M8BConfigError(f"Missing M8B feature representation: {required}")
    if reps["compact_encoded"].get("blocks") != ["clinical_baseline", "ecog"]:
        raise M8BConfigError("Compact representation blocks mismatch")
    if reps["transfer_encoded"].get("feature_space") != "F_SHARED_TRANSFER_V2":
        raise M8BConfigError("Transfer representation feature space mismatch")
    if reps["transfer_blocks"].get("feature_space") != "F_SHARED_TRANSFER_V2":
        raise M8BConfigError("Native block representation must use acquisition-restricted transfer space")

    # Compliance coverage for every model family.
    compliance = config["model_compliance"]
    for family in (
        "mitra_v2", "tabicl_v2", "tabpfn_3_5", "tabpfn_v2_fallback", "tabfm", "tabdpt",
        "native_censoring_survival", "cpu_catboost_cox", "cpu_catboost_aft", "cpu_survival_forest",
    ):
        if family not in compliance:
            raise M8BConfigError(f"Missing model compliance record: {family}")
    for blocked in BLOCKED_FAMILIES:
        entry = compliance.get(blocked, {})
        if entry.get("execution_enabled") is not False or entry.get("owner_approval_required") is not True:
            raise M8BConfigError(f"Blocked model must remain disabled pending Owner approval: {blocked}")
        if "BLOCKED" not in str(entry.get("status", "")):
            raise M8BConfigError(f"Blocked model status invalid: {blocked}")
        if not str(entry.get("required_action", "")).strip():
            raise M8BConfigError(f"Blocked model missing required Owner action: {blocked}")
    for blocked_id in ("tabpfn_3_5", "tabpfn_v2_fallback", "tabfm", "tabdpt"):
        pins = config["asset_pins"].get(blocked_id, {})
        files = pins.get("files", [])
        if not files:
            raise M8BConfigError(f"Blocked asset pins missing files: {blocked_id}")
        for f in files:
            exp = BLOCKED_ASSET_PINS[blocked_id].get(str(f.get("filename")))
            if exp is None or f.get("sha256") != exp[0] or int(f.get("size_bytes", -1)) != exp[1]:
                raise M8BConfigError(f"Blocked asset pin mismatch: {blocked_id}:{f.get('filename')}")
    for asset_id, expected in REQUIRED_ASSET_PINS.items():
        pin = config["asset_pins"].get(asset_id, {})
        if (
            pin.get("checkpoint_filename") != expected["filename"]
            or pin.get("checkpoint_sha256") != expected["sha256"]
            or int(pin.get("checkpoint_size_bytes", -1)) != expected["size_bytes"]
            or pin.get("license") != expected["license"]
        ):
            raise M8BConfigError(f"Asset pin mismatch: {asset_id}")
    if config["asset_pins"]["mitra_v2"].get("config_sha256") != REQUIRED_ASSET_PINS["mitra_v2"]["config_sha256"]:
        raise M8BConfigError("Mitra config.json SHA-256 pin mismatch")

    cands = config["candidates"]
    if not isinstance(cands, list) or not cands:
        raise M8BConfigError("M8B candidates must be a non-empty list")
    seen: set[str] = set()
    active_ids: list[str] = []
    for cand in cands:
        cid = str(cand.get("candidate_id", ""))
        if not cid or cid in seen:
            raise M8BConfigError(f"Missing or duplicate candidate_id: {cid!r}")
        seen.add(cid)
        active_ids.append(cid)
        kind = str(cand.get("model_kind", ""))
        if kind not in SUPPORTED_MODEL_KINDS:
            raise M8BConfigError(f"Unsupported M8B model_kind for {cid}: {kind}")
        family = str(cand.get("family", ""))
        if family in BLOCKED_FAMILIES:
            raise M8BConfigError(f"Blocked model family cannot appear as active candidate: {cid}")
        rep = str(cand.get("feature_representation", ""))
        if rep not in reps:
            raise M8BConfigError(f"{cid}: unknown feature representation {rep}")
        scope = str(cand.get("execution_scope", ""))
        if kind in GPU_MODEL_KINDS:
            if scope != "kaggle_gpu_research" or cand.get("device") != "cuda":
                raise M8BConfigError(f"{cid}: GPU research candidate must use cuda/kaggle_gpu_research")
            if cand.get("included_in_gpu_notebook") is not True:
                raise M8BConfigError(f"{cid}: GPU candidate must be included in GPU notebook")
            if family not in GPU_FAMILIES:
                raise M8BConfigError(f"{cid}: GPU candidate family mismatch")
            mc = cand.get("model_config", {})
            if mc.get("allow_auto_download") is not False:
                raise M8BConfigError(f"{cid}: GPU candidate must disable auto download")
            if family == "mitra_v2" and kind != "mitra_ensemble":
                if mc.get("checkpoint_sha256") != REQUIRED_ASSET_PINS["mitra_v2"]["sha256"]:
                    raise M8BConfigError(f"{cid}: Mitra checkpoint SHA-256 mismatch")
                if mc.get("config_sha256") != REQUIRED_ASSET_PINS["mitra_v2"]["config_sha256"]:
                    raise M8BConfigError(f"{cid}: Mitra config SHA-256 mismatch")
            if family == "tabicl_v2" and mc.get("checkpoint_sha256") != REQUIRED_ASSET_PINS["tabicl_v2"]["sha256"]:
                raise M8BConfigError(f"{cid}: TabICL checkpoint SHA-256 mismatch")
            if family in {"mitra_v2", "tabicl_v2"}:
                horizon = cand.get("pseudo_horizon_days")
                if int(horizon) not in ALLOWED_HORIZONS:
                    raise M8BConfigError(f"{cid}: invalid RMST pseudo horizon {horizon}")
                if cand.get("target_kind") != "kaplan_meier_jackknife_rmst_pseudo":
                    raise M8BConfigError(f"{cid}: foundation candidate must use accepted KM pseudo target")
                if cand.get("risk_conversions") != ["neg_predicted_pseudo_rmst"]:
                    raise M8BConfigError(f"{cid}: risk sign/direction contract mismatch")
                if kind == "tabicl_zero_shot" and int(mc.get("n_estimators", 0)) not in {8, 16, 32}:
                    raise M8BConfigError(f"{cid}: TabICL zero-shot estimators must be 8/16/32")
            if kind == "mitra_ensemble":
                comps = mc.get("components", [])
                if len(comps) != 2 or mc.get("fit_weights_on_validation") is not False:
                    raise M8BConfigError(f"{cid}: Mitra ensemble must be predeclared equal-weight no validation fitting")
                for comp in comps:
                    cmc = comp.get("model_config", {})
                    if cmc.get("allow_auto_download") is not False:
                        raise M8BConfigError(f"{cid}: Mitra ensemble component must disable auto download")
            if kind == "native_discrete_time":
                tc = cand.get("model_key") if False else ""
                mc = cand.get("model_config", {})
                if cand.get("target_kind") != "native_observed_survival_discrete_time":
                    raise M8BConfigError(f"{cid}: native model must use observed survival targets")
                if list(mc.get("bins_days", [])) != [0, 90, 180, 365, 545, 730, 910, 1095, 1275, 1460, 1825, 2555, 3650]:
                    raise M8BConfigError(f"{cid}: native model bins mismatch")
                if mc.get("seed_ensemble_rule") != "average_interval_hazards_before_rmst_conversion":
                    raise M8BConfigError(f"{cid}: native seed ensemble rule mismatch")
                if rep != "transfer_blocks":
                    raise M8BConfigError(f"{cid}: native model must use transfer_blocks representation")
                if cand.get("risk_conversions") != ["neg_predicted_rmst_1095_from_interval_hazards"]:
                    raise M8BConfigError(f"{cid}: native risk conversion mismatch")
            else:
                pass
        elif kind in CPU_MODEL_KINDS:
            if scope != "local_cpu_isolated" or cand.get("device") != "cpu":
                raise M8BConfigError(f"{cid}: CPU candidate must use local_cpu_isolated/cpu")
            if cand.get("included_in_gpu_notebook") is not False:
                raise M8BConfigError(f"{cid}: CPU candidate must not be in GPU notebook")
            if family not in CPU_FAMILIES:
                raise M8BConfigError(f"{cid}: CPU candidate family mismatch")
            if cand.get("target_kind") != "native_observed_survival":
                raise M8BConfigError(f"{cid}: CPU survival candidate must use observed survival targets")
            mc = cand.get("model_config", {})
            if kind.startswith("catboost") and mc.get("risk_conversion") not in {
                "catboost_cox_native_margin",
                "catboost_survival_aft_negative_predicted_time",
            }:
                raise M8BConfigError(f"{cid}: CatBoost risk conversion mismatch")
            if kind in {"random_survival_forest", "extra_survival_trees"} and mc.get("risk_conversion") != "sksurv_native_risk_score_higher_is_higher_risk":
                raise M8BConfigError(f"{cid}: survival forest risk conversion mismatch")
        else:
            raise M8BConfigError(f"Unhandled candidate kind: {kind}")
        if cand.get("stage_b_planned") and cand.get("stage_c_planned") and not cand.get("stage_d_planned"):
            # permitted; not all complete candidates need robustness shortlist
            pass
        if not any(cand.get(f"stage_{s}_planned", False) for s in ("b", "c", "d")):
            raise M8BConfigError(f"{cid}: no predeclared stage")
    if len(set(active_ids)) != len(cands):
        raise M8BConfigError("Duplicate active candidate IDs")
    for required_kind in ACTIVE_REQUIRED_MODEL_KINDS:
        if not any(c.get("model_kind") == required_kind for c in cands):
            raise M8BConfigError(f"M8B requires at least one active candidate with model_kind={required_kind}")
    if len(cands) != 22 or sum(1 for c in cands if c.get("included_in_gpu_notebook") is True) != 14:
        raise M8BConfigError("M8B.1d expects 22 active candidates (14 GPU research, 8 local CPU complementary)")
    for cand in cands:
        kind = str(cand.get("model_kind", ""))
        if kind == "mitra_zero_shot":
            raise M8BConfigError(
                f"Excluded Mitra zero-shot candidate cannot remain active under M8B.1d: {cand.get('candidate_id')}"
            )
        if kind == "mitra_ensemble":
            comps = cand.get("model_config", {}).get("components", [])
            if any(str(comp.get("model_kind")) == "mitra_zero_shot" for comp in comps):
                raise M8BConfigError(
                    f"Excluded zero-shot-containing Mitra ensemble cannot remain active: {cand.get('candidate_id')}"
                )
    excluded_cfg = config.get("excluded_candidate_configurations")
    if not isinstance(excluded_cfg, list) or len(excluded_cfg) != len(EXCLUDED_MITRA_ZERO_SHOT_CANDIDATE_IDS):
        raise M8BConfigError("M8B.1d requires three explicitly excluded Mitra zero-shot/ensemble configurations")
    excluded_ids = [str(x.get("candidate_id", "")) for x in excluded_cfg]
    if sorted(excluded_ids) != sorted(EXCLUDED_MITRA_ZERO_SHOT_CANDIDATE_IDS):
        raise M8BConfigError("Excluded Mitra zero-shot/ensemble candidate IDs mismatch")
    for item in excluded_cfg:
        cid = str(item.get("candidate_id", ""))
        if cid in seen:
            raise M8BConfigError(f"Excluded candidate cannot also be active: {cid}")
        if item.get("execution_enabled") is not False or "EXCLUDED" not in str(item.get("status", "")):
            raise M8BConfigError(f"Excluded Mitra configuration must remain explicitly disabled: {cid}")
        if not str(item.get("exclusion_reason", "")).strip() or item.get("investigation_ref") != "mitra_zero_shot_investigation":
            raise M8BConfigError(f"Excluded Mitra configuration missing investigation rationale: {cid}")
        if item.get("model_config", {}).get("allow_auto_download") is not False:
            raise M8BConfigError(f"Excluded Mitra configuration must disable auto download: {cid}")
    inv = config.get("mitra_zero_shot_investigation", {})
    if "CONFIRMED_UPSTREAM" not in str(inv.get("status", "")):
        raise M8BConfigError("Mitra zero-shot investigation status must record confirmed upstream semantics finding")
    if sorted(inv.get("excluded_candidate_ids", [])) != sorted(EXCLUDED_MITRA_ZERO_SHOT_CANDIDATE_IDS):
        raise M8BConfigError("Mitra zero-shot investigation excluded candidate IDs mismatch")
    if inv.get("active_unrelated_candidates_continue") is not True:
        raise M8BConfigError("Excluded Mitra zero-shot candidates must not block unrelated active candidates")
    if not isinstance(inv.get("verified_root_cause"), list) or len(inv["verified_root_cause"]) < 3:
        raise M8BConfigError("Mitra zero-shot investigation must record verified upstream API root cause evidence")
    for cid in config["campaign_priority_order"]:
        if cid not in seen:
            raise M8BConfigError(f"Campaign priority order references unknown candidate: {cid}")
        if cid in set(EXCLUDED_MITRA_ZERO_SHOT_CANDIDATE_IDS):
            raise M8BConfigError(f"Campaign priority order cannot reference excluded Mitra zero-shot candidate: {cid}")
    if len(config["blocked_candidate_configurations"]) != 5:
        raise M8BConfigError("Blocked candidate configurations must cover five conditional checkpoints")
    for bc in config["blocked_candidate_configurations"]:
        if bc.get("execution_enabled") is not False or "BLOCKED" not in str(bc.get("status", "")):
            raise M8BConfigError("Blocked candidate configuration must remain disabled")
        if bc.get("model_config", {}).get("allow_auto_download") is not False:
            raise M8BConfigError("Blocked candidate must disable auto download")
        if bc.get("candidate_id") in seen:
            raise M8BConfigError("Blocked candidate cannot also be active")

    gr = config["gpu_runtime"]
    if gr.get("internet_access_prohibited") is not True or gr.get("no_hosted_inference") is not True:
        raise M8BConfigError("GPU runtime must prohibit internet and hosted inference")
    if gr.get("no_runtime_model_download") is not True or gr.get("no_runtime_pip_install") is not True:
        raise M8BConfigError("GPU runtime must prohibit runtime downloads/install")
    if gr.get("no_submission_output") is not True or gr.get("test_data_access_prohibited") is not True:
        raise M8BConfigError("GPU runtime must prohibit submission output and test access")
    if gr.get("require_cuda_for_research_notebooks") is not True or gr.get("allow_cpu_fallback_for_gpu_notebooks") is not False:
        raise M8BConfigError("GPU notebooks must require CUDA without silent CPU fallback")
    if int(gr.get("kaggle_runtime_limit_hours", 0)) != 9:
        raise M8BConfigError("Kaggle runtime limit must remain 9 hours")
    if int(gr.get("target_conservative_stage_wall_seconds", 0)) >= 9 * 3600:
        raise M8BConfigError("Conservative stage budget must be below 9 hours")
    if gr.get("default_kaggle_competition_data_root") != "/kaggle/input/competitions/novartis-breastcancer":
        raise M8BConfigError("Default Kaggle competition data root mismatch")
    if list(gr.get("kaggle_competition_data_root_aliases", [])) != []:
        raise M8BConfigError("M8B.1a requires the exact Kaggle competition data root without legacy aliases")
    if gr.get("default_kaggle_model_source_root") != "/kaggle/input/datasets/procton/m8b-approved-models":
        raise M8BConfigError("Default Kaggle approved-model source root mismatch")
    if gr.get("model_source_root_override_env") != "M8B_MODEL_SOURCE_ROOT":
        raise M8BConfigError("Model source override env mismatch")
    if gr.get("default_kaggle_model_root") != "/kaggle/working/m8b-approved-models":
        raise M8BConfigError("Canonical Kaggle model workspace root mismatch")
    if gr.get("model_workspace_root_override_env") != "M8B_MODEL_WORKSPACE_ROOT":
        raise M8BConfigError("Model workspace override env mismatch")
    if gr.get("model_root_override_env") != "M8B_MODEL_ROOT":
        raise M8BConfigError("Canonical model root env assignment mismatch")
    expected_model_policy = {
        "source_discovery": "recursive_by_locked_filename_size_sha256",
        "canonical_layout": {"mitra_v2": "mitra-v2", "tabicl_v2": "tabicl-v2"},
        "symlink_only": True,
        "idempotent": True,
        "reuse_requires_link_target_and_content_verification": True,
        "reject_conflicting_destinations": True,
        "never_modify_source_directory": True,
        "blocked_models_ignored": True,
        "runtime_downloads_prohibited": True,
        "canonical_env_assignment": "M8B_MODEL_ROOT",
        "source_directory_override_description": "Environment override for alternative attachment locations and local development; read-only source directory is never modified.",
        "workspace_directory_override_description": "Environment override for local development canonical symlink workspace; defaults to /kaggle/working/m8b-approved-models.",
    }
    if gr.get("model_asset_resolution_policy") != expected_model_policy:
        raise M8BConfigError("Model asset resolution policy mismatch")
    preflight_policy = gr.get("preflight_execution_policy", {})
    if (
        preflight_policy.get("gpu_only_preflight") is not True
        or preflight_policy.get("independent_cpu_foundation_training_removed") is not True
        or preflight_policy.get("cpu_gpu_training_parity_status") != "NOT_EVALUATED_GPU_ONLY"
        or preflight_policy.get("candidate_level_results") is not True
        or preflight_policy.get("persist_candidate_evidence_immediately") is not True
        or preflight_policy.get("resume_completed_candidate_evidence") is not True
        or preflight_policy.get("reuse_valid_candidate_and_component_evidence") is not True
        or preflight_policy.get("retrain_ensemble_components_solely_for_deterministic_aggregation") is not False
        or preflight_policy.get("partial_candidate_eligibility_allowed") is not True
        or preflight_policy.get("admit_unverified_blocked_or_failed_candidates") is not False
        or preflight_policy.get("preserve_cuda_verification_finite_predictions_same_device_reproducibility_risk_direction_query_invariance") is not True
    ):
        raise M8BConfigError("M8B.1d GPU-only candidate-level preflight execution policy mismatch")
    accelerated = gr.get("accelerated_screening_policy", {})
    if (
        accelerated.get("first_frozen_fold_first") is not True
        or accelerated.get("persist_first_fold_result_and_resource_measurements") is not True
        or accelerated.get("assess_runtime_feasibility_after_first_fold") is not True
        or accelerated.get("continue_remaining_four_folds_for_eligible_candidates") is not True
        or int(accelerated.get("frozen_stage_b_repeat_seed", -1)) != 2027
        or list(accelerated.get("frozen_stage_b_outer_folds", [])) != [0, 1, 2, 3, 4]
        or accelerated.get("preserve_frozen_splits_and_outcome_isolation") is not True
        or accelerated.get("avoid_unnecessary_gpu_idle_between_preflight_and_screening") is not True
    ):
        raise M8BConfigError("M8B.1d accelerated first-fold-first Stage B screening policy mismatch")
    native_policy = gr.get("native_survival_preflight_policy", {})
    if (
        native_policy.get("standardized_lifecycle_metadata_key") != "fit_predict_lifecycle"
        or native_policy.get("same_fitted_state_cpu_gpu_inference_parity_required") is not True
        or native_policy.get("same_fitted_state_parity_uses_identical_learned_parameters") is not True
        or native_policy.get("independent_cross_device_training_sensitivity_status") != "NOT_EVALUATED_GPU_ONLY"
        or native_policy.get("independent_cross_device_training_sensitivity_separate_from_inference_parity") is not True
        or native_policy.get("observed_historical_independent_training_failure_evidence_preserved") is not True
    ):
        raise M8BConfigError("M8B.1d native survival preflight contract mismatch")
    if gr.get("notebook_default_phase") != "stage_b_screen":
        raise M8BConfigError("Notebook default phase mismatch")
    if list(gr.get("notebook_phase_options", [])) != ["stage_b_screen", "stage_c_validation", "stage_d_robustness"]:
        raise M8BConfigError("Notebook phase options mismatch")
    if gr.get("phases", {}) == {}:
        raise M8BConfigError("Notebook phases must be documented")
    if len(gr.get("phases", {})) != 4:
        raise M8BConfigError("M8B must document four campaign phases")

    gates = gr.get("stage_gates", {})
    if set(gates) != {"stage_a_preflight", "stage_b_screen", "stage_c_validation", "stage_d_robustness"}:
        raise M8BConfigError("M8B stage_gates must define Stage A/B/C/D gates")
    if gates["stage_b_screen"].get("requires_successful_applicable_gpu_preflight") is not True:
        raise M8BConfigError("Stage B must require successful applicable GPU preflight")
    for phase_key in ("stage_c_validation", "stage_d_robustness"):
        gate = gates[phase_key]
        if gate.get("requires_explicit_authorization") is not True or gate.get("requires_stage_b_review") is not True:
            raise M8BConfigError(f"{phase_key} must require explicit Architect/Owner authorization after Stage B review")
        if not str(gate.get("authorization_env", "")).strip() or not str(gate.get("authorization_reference_env", "")).strip():
            raise M8BConfigError(f"{phase_key} authorization env contract missing")
    if gates["stage_d_robustness"].get("requires_complete_stage_c_clean_checkpoints") is not True:
        raise M8BConfigError("Stage D must require complete Stage C clean checkpoints")
    if float(sd.get("clean_refit_prediction_max_abs_tolerance", 0.0)) <= 0.0:
        raise M8BConfigError("Stage D clean refit tolerance must be positive")
    if float(sd.get("clean_refit_ranking_spearman_min", 0.0)) <= 0.0 or float(sd.get("clean_refit_ranking_spearman_min")) > 1.0:
        raise M8BConfigError("Stage D clean refit rank Spearman floor invalid")
    if "one deterministic per-component refit" not in str(sd.get("prediction_state_strategy", "")):
        raise M8BConfigError("Stage D prediction-state strategy must document deterministic refit and same fitted state")
    dep = config["gpu_runtime_dependencies"]
    if dep.get("runtime_profile_id") != M8B_RUNTIME_PROFILE_ID:
        raise M8BConfigError("Kaggle-native runtime profile ID mismatch")
    if dep.get("runtime_profile_version") != M8B_RUNTIME_PROFILE_VERSION:
        raise M8BConfigError("Kaggle-native runtime profile version mismatch")
    if dep.get("runtime_profile_milestone") != "M8B.1b":
        raise M8BConfigError("Kaggle-native runtime profile milestone mismatch")
    if dep.get("python_requires") != ">=3.13,<3.14":
        raise M8BConfigError("Kaggle-native runtime Python range must be >=3.13,<3.14")
    if dep.get("native_runtime_packages") != REQUIRED_NATIVE_GPU_DEPENDENCIES:
        raise M8BConfigError("Native Kaggle runtime package pins mismatch")
    if dep.get("additional_packages") != REQUIRED_ADDITIONAL_GPU_DEPENDENCIES:
        raise M8BConfigError("Additional dependency pins mismatch")
    if dep.get("pinned_packages") != REQUIRED_GPU_DEPENDENCIES:
        raise M8BConfigError("Pinned GPU research package versions mismatch")
    if "kaggle_install_dependencies" in dep:
        raise M8BConfigError("Use additional_kaggle_install_dependencies for Kaggle-native profile")
    additional_list = dep.get("additional_kaggle_install_dependencies", [])
    if tuple(additional_list) != M8B_KAGGLE_ADDITIONAL_DEPENDENCIES:
        raise M8BConfigError("Additional Kaggle dependency pins mismatch")
    if dep.get("kaggle_native_package_reinstall_prohibited") is not True:
        raise M8BConfigError("Native Kaggle package reinstall prohibition must be enabled")
    if list(dep.get("kaggle_native_package_names_protected", [])) != list(M8B_NATIVE_PACKAGE_NAMES_PROTECTED):
        raise M8BConfigError("Protected native Kaggle package list mismatch")
    for spec in additional_list:
        spec_name = re.split(r"[=<>!\[]", str(spec), maxsplit=1)[0].strip().lower()
        if spec_name in {name.lower() for name in M8B_NATIVE_PACKAGE_NAMES_PROTECTED}:
            raise M8BConfigError(f"Additional Kaggle dependencies must not pin native package: {spec_name}")
    if list(dep.get("required_import_modules", [])) != list(M8B_REQUIRED_IMPORT_MODULES):
        raise M8BConfigError("Required import module list mismatch")
    if dep.get("module_version_probes") != REQUIRED_MODULE_VERSION_PROBES:
        raise M8BConfigError("Module version probe mapping mismatch")
    if list(dep.get("modules_without_exposed_version", [])) != list(M8B_MODULES_WITHOUT_EXPOSED_VERSION):
        raise M8BConfigError("Modules without exposed version list mismatch")
    if dep.get("torch_cuda_build_policy") != M8B_TORCH_CUDA_BUILD_POLICY:
        raise M8BConfigError("Torch CUDA build suffix policy mismatch")
    if dep.get("target_gpu_hardware") != M8B_TARGET_GPU_HARDWARE:
        raise M8BConfigError("Target GPU hardware compatibility contract mismatch")
    fresh = dep.get("fresh_process_import_diagnostics", {})
    if fresh.get("enabled") is not True or fresh.get("required_in_preflight") is not True:
        raise M8BConfigError("Fresh-process import diagnostics must be enabled and required in preflight")
    if float(fresh.get("timeout_seconds", 0)) <= 0.0:
        raise M8BConfigError("Fresh-process import diagnostics timeout must be positive")
    if fresh.get("offline_env") != M8B_FRESH_PROCESS_OFFLINE_ENV:
        raise M8BConfigError("Fresh-process diagnostics offline environment mismatch")
    if not str(dep.get("dependency_verification", "")).strip():
        raise M8BConfigError("Dependency verification contract required")
    if dep.get("blocked_packages_not_installed") != {"tabpfn": None, "tabfm": None, "tabdpt": None}:
        raise M8BConfigError("Blocked packages must not be installed in default GPU environment")
    if not str(dep.get("torch_pin_rationale", "")).strip():
        raise M8BConfigError("torch pin rationale required")
    compat = dep.get("compatibility_evidence", {})
    if compat.get("resolution_status") != "CLEAN_NO_CONFLICTS" or int(compat.get("resolved_package_count", 0)) < 100:
        raise M8BConfigError("Runtime profile compatibility evidence invalid or incomplete")
    if compat.get("torch_wheel_metadata", {}).get("version") != "2.11.0+cu130":
        raise M8BConfigError("Torch CUDA wheel compatibility metadata mismatch")
    if compat.get("external_owner_observed_gpu_evidence", {}).get("status") != "OWNER_REPORTED_EXTERNAL_OBSERVATION_NOT_LOCAL_EXECUTION":
        raise M8BConfigError("Owner-observed GPU evidence must remain clearly external")
    if dep.get("local_research_environment_preserved") != M8B_LOCAL_RESEARCH_ENVIRONMENT_PRESERVED:
        raise M8BConfigError("Existing local research environment preservation contract mismatch")
    if dep.get("local_cpu_isolated_env", {}).get("packages", {}).get("scikit-survival") != "0.28.0":
        raise M8BConfigError("Local CPU isolated environment pins mismatch")

    rb = config["result_bundle"]
    if rb.get("schema_version") != "m8b-research-result-bundle-v1":
        raise M8BConfigError("Result bundle schema mismatch")
    if rb.get("private_oof_default") is not False or rb.get("public_bundle_must_not_contain_patient_level_oof") is not True:
        raise M8BConfigError("Result bundle privacy default mismatch")
    nb = config["notebooks"]
    if "research" not in str(nb.get("research_directory", "")):
        raise M8BConfigError("Research notebooks must live under notebooks/research")
    if not str(nb.get("preflight", {}).get("path", "")).startswith("notebooks/research/"):
        raise M8BConfigError("Preflight notebook must be in notebooks/research")
    if not str(nb.get("screening", {}).get("path", "")).startswith("notebooks/research/"):
        raise M8BConfigError("Screening notebook must be in notebooks/research")
    if nb.get("plain_readable_python_cells") is not True:
        raise M8BConfigError("Research notebooks must use plain readable Python cells")
    for prohibited in ("encoded_source_literal", "compressed_source_payload", "runtime_module_reconstruction", "runtime_package_install", "runtime_model_download", "leaderboard_output"):
        if prohibited not in nb.get("prohibited_mechanisms", []):
            raise M8BConfigError(f"Research notebook policy missing prohibited mechanism: {prohibited}")
    for key, expected in (
        ("readiness", "reports/M8B_1_gpu_research_readiness.md"),
        ("provenance_registry", "reports/m8b_model_provenance_registry.json"),
        ("dependency_manifest", "reports/m8b_gpu_dependency_manifest.json"),
        ("input_manifest", "reports/m8b_kaggle_input_manifest.json"),
        ("campaign_plan", "reports/m8b_gpu_campaign_plan.md"),
        ("kaggle_native_runtime_alignment", "reports/M8B_1b_kaggle_native_runtime_alignment.md"),
        ("model_asset_resolution", "reports/M8B_1c_model_asset_resolution.md"),
        ("accelerated_gpu_research", "reports/M8B_1d_accelerated_gpu_research.md"),
    ):
        if config["reports"].get(key) != expected:
            raise M8BConfigError(f"M8B required report path mismatch: {key}")
    return config, config_sha


def candidate_by_id(config: Mapping[str, Any], candidate_id: str) -> dict[str, Any]:
    for cand in config["candidates"]:
        if cand["candidate_id"] == candidate_id:
            return dict(cand)
    raise M8BConfigError(f"Unknown M8B candidate: {candidate_id}")


def assert_candidate_executable(candidate: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    family = str(candidate.get("family", ""))
    if family in BLOCKED_FAMILIES:
        raise M8BConfigError(f"Blocked model family cannot execute: {family}")
    kind = str(candidate.get("model_kind", ""))
    components = candidate.get("model_config", {}).get("components", []) if isinstance(candidate.get("model_config"), Mapping) else []
    if kind == "mitra_zero_shot" or (
        kind == "mitra_ensemble"
        and any(str(comp.get("model_kind")) == "mitra_zero_shot" for comp in components)
    ):
        raise M8BConfigError(
            "Mitra-v2 zero-shot and zero-shot-containing ensemble candidates are excluded under M8B.1d: "
            "upstream non-stock ViewSpec hooks override fine_tune=False with 50 training epochs and 8 bagged child fits; "
            "true zero-shot inference is not established."
        )
    compliance = config["model_compliance"].get(family, {})
    if compliance.get("execution_enabled") is not True or "BLOCKED" in str(compliance.get("status", "")):
        raise M8BConfigError(f"Model family is not enabled: {family}")
    if candidate.get("execution_enabled", True) is False:
        raise M8BConfigError(f"Candidate is disabled: {candidate.get('candidate_id')}")


def select_stage_candidates(config: Mapping[str, Any], stage_key: str) -> list[dict[str, Any]]:
    if stage_key not in {"stage_b_screen", "stage_c_validation", "stage_d_robustness"}:
        raise M8BConfigError(f"Unknown M8B research phase: {stage_key}")
    flag = {
        "stage_b_screen": "stage_b_planned",
        "stage_c_validation": "stage_c_planned",
        "stage_d_robustness": "stage_d_planned",
    }[stage_key]
    selected = [
        dict(c) for c in config["candidates"]
        if c.get("included_in_gpu_notebook") is True and c.get(flag) is True
    ]
    order = {cid: i for i, cid in enumerate(config["campaign_priority_order"])}
    selected.sort(key=lambda c: (order.get(c["candidate_id"], 10**6), c["candidate_id"]))
    return selected
