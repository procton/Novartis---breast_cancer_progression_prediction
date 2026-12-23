"""M8A foundation-model research configuration contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M8A_CONFIG_SCHEMA = "m8a-foundation-models-config-v1"
M8A_STARTING_CHECKPOINT = "a6969d8cb51f98f4151f03c0d5074cf3d2a70598"
M8A_K03_CONFIG_SHA256 = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
SUPPORTED_MODEL_KINDS = (
    "survivalpfn",
    "survpfn",
    "tabicl",
    "neural_cox",
    "discrete_time_nn",
)
REQUIRED_CHECKPOINTS = {
    "survivalpfn": ("survivalpfn_v0.1.pt", "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"),
    "survpfn": ("survpfn_nr.pt", "103e6d59a845b056d9cb6620388e8fcd0e11216c6bae322d09e38c7d2ee4de2d"),
    "tabicl": ("tabicl-regressor-v2-20260212.ckpt", "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"),
}


class M8AConfigError(RuntimeError):
    """Invalid M8A configuration contract."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_m8a_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M8AConfigError(f"M8A configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = hashlib.sha256(raw).hexdigest()
        try:
            config = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise M8AConfigError("M8A configuration is not valid UTF-8 JSON") from exc
    if config.get("schema_version") != M8A_CONFIG_SCHEMA:
        raise M8AConfigError("M8A configuration schema_version mismatch")
    if config.get("starting_checkpoint") != M8A_STARTING_CHECKPOINT:
        raise M8AConfigError("M8A starting_checkpoint mismatch")
    for key in (
        "owner_reported_external_evaluation",
        "k03_reference",
        "validation",
        "preprocessing",
        "local_environment",
        "feature_representations",
        "risk_conversions",
        "pseudo_observation_adaptation",
        "candidates",
        "stages",
        "m8b_gpu_preparation",
        "reports",
    ):
        if key not in config:
            raise M8AConfigError(f"M8A configuration missing key: {key}")
    if config["k03_reference"].get("config_sha256") != M8A_K03_CONFIG_SHA256:
        raise M8AConfigError("M8A K03 reference config SHA-256 mismatch")
    ext = config["owner_reported_external_evaluation"]
    if ext.get("status") != "supplementary_external_evidence_only_not_tuning_oracle":
        raise M8AConfigError("Owner-reported external evidence status must be supplementary only")
    if ext.get("public_scores_never_used_for_hyperparameter_optimization") is not True:
        raise M8AConfigError("Public scores must never be used for hyperparameter optimization")
    validation = config["validation"]
    if int(validation.get("development_partition_size", -1)) != 974:
        raise M8AConfigError("M8A validation must use frozen 974-patient development partition")
    if int(validation.get("confirmation_partition_size", -1)) != 172:
        raise M8AConfigError("M8A must preserve untouched 172-patient confirmation partition")
    reps = config["feature_representations"]
    for required in ("compact_encoded", "transfer_encoded", "clin8_raw", "pca8_compact", "pca8_transfer"):
        if required not in reps:
            raise M8AConfigError(f"M8A missing feature representation: {required}")
    if len(reps["clin8_raw"]["columns"]) != 8 or int(reps["clin8_raw"]["n_features"]) != 8:
        raise M8AConfigError("clin8_raw representation must contain exactly 8 columns")
    for rep_name in ("pca8_compact", "pca8_transfer"):
        if int(reps[rep_name]["n_components"]) != 8:
            raise M8AConfigError(f"{rep_name} must have 8 components")
    pp = config["pseudo_observation_adaptation"]
    if pp.get("clipping") != "never clip pseudo-observations to nominal [0,H] survival-time range":
        raise M8AConfigError("M8A pseudo-observation clipping policy must explicitly forbid clipping")
    policy = pp.get("support_policy", {})
    if int(policy.get("min_at_risk_at_horizon", 0)) <= 0 or int(
        policy.get("min_observed_events_at_or_before_horizon", 0)
    ) <= 0:
        raise M8AConfigError("M8A pseudo support policy minima must be positive")
    if list(pp.get("horizons_days", [])) != [365, 730, 1095]:
        raise M8AConfigError("M8A predeclared pseudo horizons must be [365, 730, 1095]")
    expected_survivalpfn_conversions = [
        "neg_median",
        "neg_rmst_365",
        "neg_rmst_730",
        "neg_rmst_1095",
        "progression_prob_365",
        "progression_prob_730",
        "progression_prob_1095",
    ]
    if config["risk_conversions"]["survivalpfn"]["predeclared"] != expected_survivalpfn_conversions:
        raise M8AConfigError("SurvivalPFN risk conversion set mismatch")
    if config["risk_conversions"]["survivalpfn"]["primary"] != "neg_median":
        raise M8AConfigError("SurvivalPFN primary risk conversion must be neg_median")
    candidates = config["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise M8AConfigError("M8A candidates must be a non-empty list")
    seen: set[str] = set()
    for cand in candidates:
        cid = str(cand.get("candidate_id", ""))
        if not cid or cid in seen:
            raise M8AConfigError(f"Missing or duplicate candidate_id: {cid!r}")
        seen.add(cid)
        kind = str(cand.get("model_kind", ""))
        if kind not in SUPPORTED_MODEL_KINDS:
            raise M8AConfigError(f"Unsupported model_kind for {cid}: {kind}")
        rep = str(cand.get("feature_representation", ""))
        if rep not in reps:
            raise M8AConfigError(f"{cid}: unknown feature representation {rep}")
        convs = list(cand.get("risk_conversions", []))
        if not convs or cand.get("primary_risk_conversion") not in convs:
            raise M8AConfigError(f"{cid}: invalid risk conversion contract")
        mc = dict(cand.get("model_config", {}))
        if kind in REQUIRED_CHECKPOINTS:
            fname, digest = REQUIRED_CHECKPOINTS[kind]
            if mc.get("checkpoint_filename") != fname or mc.get("checkpoint_sha256") != digest:
                raise M8AConfigError(f"{cid}: checkpoint filename/SHA-256 mismatch")
            if mc.get("device") != "cpu":
                raise M8AConfigError(f"{cid}: local config must use CPU device")
        if kind == "survpfn" and rep not in {"clin8_raw", "pca8_compact", "pca8_transfer"}:
            raise M8AConfigError(f"{cid}: SurvPFN must use a 2-10 column representation")
        if kind == "tabicl" and int(cand.get("pseudo_horizon_days", -1)) not in {365, 730, 1095}:
            raise M8AConfigError(f"{cid}: TabICL candidate requires predeclared pseudo horizon")
        if kind == "tabicl" and mc.get("allow_auto_download") is not False:
            raise M8AConfigError(f"{cid}: TabICL offline loading requires allow_auto_download=false")
        if kind == "tabicl" and mc.get("kv_cache") is not False:
            raise M8AConfigError(f"{cid}: TabICL fixed config currently requires kv_cache=false")
    stage_b = config["stages"]["stage_b"]
    if int(stage_b.get("repeat_seed", -1)) != 2027 or list(stage_b.get("outer_folds", [])) != [0, 1, 2, 3, 4]:
        raise M8AConfigError("M8A Stage B must use frozen 2027 repeat outer folds 0-4")
    if stage_b.get("confirmation_used") is not False:
        raise M8AConfigError("M8A Stage B must not use confirmation partition")
    stage_c = config["stages"]["stage_c"]
    if int(stage_c.get("total_folds", -1)) != 15 or list(stage_c.get("repeat_seeds", [])) != [2027, 2028, 2029]:
        raise M8AConfigError("M8A Stage C must use all 15 frozen folds")
    if stage_c.get("confirmation_used") is not False:
        raise M8AConfigError("M8A Stage C must not use confirmation partition")
    stage_d = config["stages"]["stage_d"]
    if len(stage_d.get("scenarios", [])) != 13:
        raise M8AConfigError("M8A Stage D must cover all 13 frozen robustness scenarios")
    if stage_d.get("paired_bootstrap_B") != 2000 or stage_d.get("paired_bootstrap_seed") != 3201:
        raise M8AConfigError("M8A Stage D paired bootstrap protocol mismatch")
    if config["m8b_gpu_preparation"].get("no_notebook_generated_in_m8a") is not True:
        raise M8AConfigError("M8A must not generate Kaggle notebooks")
    return config, config_sha
