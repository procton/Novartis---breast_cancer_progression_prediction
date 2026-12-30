# M32A Foundation Models and Competitive Dependency Reassessment

**Final status:** `M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED`
**Milestone:** M32A | **Date:** 2026-12-30 | **Starting checkpoint:** `13ef8ab7f1bba74ba7506fb553766807b87f647d`
**Config file SHA-256:** `3165de2f1e4a5a33f3485dcb69b5f81506239228d75d0292f93e89cd9da92d8a` | **Implementation combined SHA-256:** `935cedd69f08a1303b36b6056cf727b26ec8f4f00084677adb05e2d9d972ef98`
**Aggregate-only, no patient identifiers.** No real-patient training, new dependency installation, checkpoint download, license acceptance, restricted access, GPU execution, notebook generation/execution, Kaggle execution/submission or confirmation/hidden-test access occurred.

## Executive answers (candid)
1. **Which genuinely new competitive model can be tested immediately?** No new external foundation model is legally and technically cleared for immediate execution. The only hard-blocker-free model class immediately CPU-testable is a **model-free safe public kernel methodology correction** (rubric 68/100, below the 70 immediate threshold), while the strongest material dependency candidate is CatBoost exact public-like variants (score 71/100, conditional on Owner runtime diagnostic).
2. **Immediately CPU-runnable model?** The safe kernel correction (poly2/poly3/RBF/additive-pair spectral Cox/pairwise ranking) runs with existing `numpy`/`scipy` in `.venv` and both native profiles; no install needed. It is not a new foundation model and historical M16.2 kernels were uniformly negative.
3. **CatBoost technical accessibility without changing Kaggle base libraries?** Local isolated `experiments/local/m8b/venv_cpu` already has `catboost==1.2.10` (Apache-2.0) and a synthetic-only probe verified Cox/AFT/classifier risk direction; however CatBoost is **absent from the two validated native profiles**, so Kaggle accessibility is unknown until Owner runs the read-only runtime diagnostic. POLICY A forbids replacing/shadowing base libraries; any optional dependency needs POLICY B clearance and explicit Owner authorization.
4. **TabPFN legal/technical eligibility?** **Not eligible now.** v2 code is Apache-2.0 but v2 weights use Prior Labs License 1.1 with extra attribution/naming terms, exact Kaggle checkpoint/wheel identity cannot be confirmed (current HF metadata differs from M8A record), runtime/packages are absent/non-native, and public runtime pip install violates POLICY A. v3.5 weights are non-commercial/prohibited.
5. **Does SurvivalPFN deserve another experiment?** No. Same 75,435,990-byte checkpoint, same upstream implementation, Apache-2.0 and already negative standalone (compact 0.607937, transfer SVD99 0.590102, 0/15 wins vs K03); public trial Day100 role/landmark_table/50-50 rank conversion is different but low expected value and governance-sensitive.
6. **Did M16.2 materially differ from the actual public kernel?** Yes materially: M16.2 implemented only linear/poly2, used encoded-column rank-Gaussian with eps 1e-6/no clip, absolute eigen threshold 1e-8 and no CatBoost/multi-kernel rank blend; public active K block uses poly2/poly3/RBF/additive-pair, raw-column rank-Gaussian eps 1e-3 with +-4 clip, relative eigen cutoff and six-member blend with CatBoost AFT. Synthetic diagnostics confirm poly2 equivalence (max diff 0.0e+00) and material differences for poly3/RBF/additive and preprocessing (train max abs diff 0.154395). Public leaderboard attribution remains impossible.
7. **Is GPU access scientifically justified?** No. No candidate qualifies for GPU; Mitra v2 requires CUDA but historical overhead/evidence remain unresolved, sap-rpt-1-oss is blocked and recommends >=80 GB GPU; POLICY C CPU preference remains and local GPU is absent.
8. **Largest historical restriction opportunity cost?** The largest unquantified opportunity cost is the external-model/runtime block that prevented any project evaluation of TabPFN v2 despite its prominent public P-block role, compounded by the CatBoost dependency/runtime gap and governance exclusions of transductive batch ranks/acquisition proxies/board-derived weights. No causal or numerical attribution of public leaderboard performance is possible.
9. **Single best next experiment?** First, Owner runs `reports/m32a_kaggle_native_runtime_diagnostic.py` on Kaggle and catalogues attached assets. If CatBoost is natively available/compatible and POLICY B is authorized, M32B H1 (safe CatBoost native survival variants with matched controls) is the best bounded next experiment; otherwise H2 (safe kernel methodology correction) is the only immediately executable fallback with lower expected value.

## Scope, method and source coverage
- Static inspection of three untracked public reference notebooks (hashes verified; never executed/imported/copied), all historical M8A/M8B/M9.3/M16.2/M18D/M31A/M31B evidence, existing local environments (read-only), and public official docs/PyPI/HF/package/license metadata accessed 2026-12-30 to `/tmp` only.
- External source registry: 30 primary sources (20 external/metadata retrieved, 9 local/static). Live Kaggle competition pages returned shell HTML without login; exact Kaggle attachment/wheel hashes remain unverified.
- Synthetic diagnostics: no real patient data; kernel PSD/formula/centering/eigen/rank-Gaussian/objective gradient checks and CatBoost isolated-env synthetic probe.

## Public component inventory (21 components)
Families: `{"CatBoost survival family": 4, "Kernel K block": 5, "Public feature representation": 1, "Public kernel catalog": 1, "RMST multi-horizon regressors": 1, "SurvivalPFN v0.1 trial Day100 component": 1, "TabPFN v2 P block": 4, "Wide W block": 4}`.
| Component | Family | License status | M32A disposition |
|---|---|---|---|
| PUBLIC_TABPFN_V2_REGRESSOR_MARTINGALE | TabPFN v2 P block | Code Apache-2.0; v2 weights Prior Labs License 1.1 (additional attribution/naming obligati | BLOCKED_PENDING_LICENSE_AND_ASSET_CLEARANCE_AND_OWNER_RUNTIME_DIAGNOSTIC |
| PUBLIC_TABPFN_V2_REGRESSOR_RANK | TabPFN v2 P block | Same as PUBLIC_TABPFN_V2_REGRESSOR_MARTINGALE. | BLOCKED_PENDING_LICENSE_AND_ASSET_CLEARANCE_AND_OWNER_RUNTIME_DIAGNOSTIC |
| PUBLIC_TABPFN_V2_REGRESSOR_LOGTIME | TabPFN v2 P block | Same as PUBLIC_TABPFN_V2_REGRESSOR_MARTINGALE. | BLOCKED_PENDING_LICENSE_AND_ASSET_CLEARANCE_AND_OWNER_RUNTIME_DIAGNOSTIC |
| PUBLIC_TABPFN_V2_CLASSIFIER_HORIZONS | TabPFN v2 P block | Same as PUBLIC_TABPFN_V2_REGRESSOR_MARTINGALE. | BLOCKED_PENDING_LICENSE_AND_ASSET_CLEARANCE_AND_OWNER_RUNTIME_DIAGNOSTIC |
| PUBLIC_SURVIVALPFN_DAY100_TRIAL | SurvivalPFN v0.1 trial Day100 component | Apache-2.0 code and checkpoint; synthetic survival-prior pretraining documented. | NO_NEW_JUSTIFIED_EXPERIMENT_PUBLIC_ROLE_DIFFERENT_BUT_NO_AFFIRMATIVE_SIGNAL |
| PUBLIC_CATBOOST_AFT_SURVIVAL | CatBoost survival family | Apache-2.0; no external checkpoint. | CONDITIONAL_DEPENDENCY_AND_OWNER_RUNTIME_DIAGNOSTIC_REQUIRED |
| PUBLIC_CATBOOST_COX_SURVIVAL | CatBoost survival family | Apache-2.0. | CONDITIONAL_DEPENDENCY_AND_OWNER_RUNTIME_DIAGNOSTIC_REQUIRED |
| PUBLIC_CATBOOST_HORIZON_CLASSIFIERS | CatBoost survival family | Apache-2.0. | CONDITIONAL_DEPENDENCY_AND_OWNER_RUNTIME_DIAGNOSTIC_REQUIRED |
| PUBLIC_CATBOOST_INTERVAL_HAZARD | CatBoost survival family | Apache-2.0. | CONDITIONAL_DEPENDENCY_AND_OWNER_RUNTIME_DIAGNOSTIC_REQUIRED |
| PUBLIC_KERNEL_POLY2_COX | Kernel K block | Original/third-party notebook methodology; reimplementable from mathematical specification | MODEL_FREE_PUBLIC_METHODOLOGY_CORRECTION_SAFE_SUBSET_CPU_EXECUTABLE |
| PUBLIC_KERNEL_POLY2_PAIRWISE_RANK | Kernel K block | Reimplementable mathematical methodology. | MODEL_FREE_PUBLIC_METHODOLOGY_CORRECTION_SAFE_SUBSET_CPU_EXECUTABLE |
| PUBLIC_KERNEL_POLY3 | Kernel K block | Reimplementable mathematical methodology. | MODEL_FREE_PUBLIC_METHODOLOGY_CORRECTION_SAFE_SUBSET_CPU_EXECUTABLE |
- Full inventory: `reports/m32a_public_component_inventory.json`.
- Public weight/transductive warnings: board-derived weights, batch rank01, acquisition/missingness proxies and masked-code features are not admissible as-is.

## Kernel methodology comparison (M16.2 vs actual public)
- M16.2 Stage C1 (5 folds, repeat 2027, REF_K03 0.656512) kernel Cox **0.634416** (delta `-0.022097`), kernel rank **0.637646** (`-0.018866`), martingale XGB 0.646226 (`-0.010287`); full 15-fold reference reconstruction 0.649927529242. All Stage C1 candidates negative.
- Synthetic checks: all six evaluated kernels PSD/finite; M16.2 poly2 equals public poly2 (max diff 0.0e+00); public poly3/RBF/additive matrices differ materially from M16.2 poly2; double-centering max diff 0.0e+00; public relative eigen cutoff 1.340e-06 vs absolute 1e-8 (kept dims M16.2 28 vs public 28); rank-Gaussian train max diff 0.154395, query max diff 0.063920; transductive batch rank01 changes existing rows by up to 0.5; objective gradients PASS (Cox FD error 6.95e-08, pairwise 1.87e-08).
- Full detail: `reports/m32a_kernel_methodology_comparison.json`.

## Model-specific assessments (summary)
- **TabPFN**: `reports/m32a_tabpfn_assessment.md` — blocked license/asset/runtime; v3.5 non-commercial; exact HF vs M8A checkpoint mismatch.
- **SurvivalPFN**: `reports/m32a_survivalpfn_assessment.md` — Apache-2.0, same checkpoint, historically negative; no new experiment.
- **TabICL/Mitra**: `reports/m32a_tabicl_mitra_reassessment.md` — TabICL historically negative/not public; Mitra GPU-required/not justified.
- **CatBoost**: `reports/m32a_catboost_assessment.md` — conditional dependency opportunity (score 71), synthetic probe status `PASS_SYNTHETIC_ONLY` (Cox corr `0.9208139167`, AFT negative-time corr `0.9022808505`, classifier corr `0.7024205292`), runtime diagnostic required.
- **Additional shortlist** (6 models; `reports/m32a_additional_model_shortlist.csv`): TabDPT blocked provenance; TabFM non-commercial; LimiX-2 custom/noncommercial; sap-rpt-1-oss provenance/research-only/GPU; SurvFM framework not new model; CARTE heavy deps/no native survival.
- **Survival target matrix**: `reports/m32a_survival_target_matrix.csv` (19 rows) distinguishes native censored survival vs pseudo-target/horizon adapters.
- **Dependency compatibility matrix**: `reports/m32a_dependency_compatibility_matrix.csv` (17 rows) records local/native/isolated status and POLICY decisions.
- **Dependency graph**: `reports/m32a_dependency_graph.json`.
- **License/eligibility matrix**: `reports/m32a_license_and_eligibility_matrix.csv` (12 rows).

## Rubric ranking, hard blockers and sensitivity
Weights frozen before scoring: {"cpu_gpu_feasibility": 10, "evidence_of_complementary_signal": 15, "implementation_risk": 5, "license_and_competition_eligibility": 15, "material_novelty_vs_historical_research": 15, "native_runtime_compatibility": 10, "reproducibility_and_offline_deployment": 10, "scientific_relevance_to_censored_outcomes": 20}. Hard blockers override scores.
| Candidate | Score | Category | Hard blocker | Model-specific status |
|---|---:|---|---|---|
| CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE | 71 | conditional_dependency | no | `M32A_MODEL_CONDITIONAL_DEPENDENCY_OWNER_RUNTIME_DIAGNOSTIC` |
| KERNEL_METHODOLOGY_CORRECTION_SAFE | 68 | model_free_public_methodology_correction | no | `M32A_MODEL_IMMEDIATELY_CPU_TESTABLE` |
| SURVFM_0_2 | 59 | framework_not_new_model | no | `M32A_MODEL_FRAMEWORK_NOT_NEW_MODEL` |
| SURVIVALPFN_V01 | 59 | historically_negative | no | `M32A_MODEL_ALREADY_EVALUATED_NEGATIVE` |
| TABPFN_V2 | 56 | blocked | YES | `M32A_MODEL_BLOCKED_LICENSE_OR_ASSET_CLEARANCE` |
| TABDPT_V1_3 | 52 | blocked | YES | `M32A_MODEL_BLOCKED_DATA_PROVENANCE` |
| TABICL_V2 | 51 | historically_negative | no | `M32A_MODEL_NO_NEW_JUSTIFIED_EXPERIMENT` |
| TABPFN_V35 | 51 | blocked | YES | `M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE` |
| MITRA_V2 | 44 | conditional_gpu_not_justified | no | `M32A_MODEL_CONDITIONAL_GPU_NOT_JUSTIFIED` |
| TABFM_1_1 | 37 | blocked | YES | `M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE` |
| CARTE_0_0_26 | 36 | not_justified | no | `M32A_MODEL_NO_NEW_JUSTIFIED_EXPERIMENT` |
| LIMIX_2 | 36 | blocked | YES | `M32A_MODEL_BLOCKED_NONCOMMERCIAL_OR_CUSTOM_LICENSE` |
| SAP_RPT_1_OSS | 33 | blocked | YES | `M32A_MODEL_BLOCKED_DATA_PROVENANCE` |
- Non-blocked baseline order: CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE, KERNEL_METHODOLOGY_CORRECTION_SAFE, SURVFM_0_2, SURVIVALPFN_V01, TABICL_V2, MITRA_V2, CARTE_0_0_26.
- Sensitivity top non-blocked candidate: `{"baseline": "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE", "compliance_risk_penalized": "KERNEL_METHODOLOGY_CORRECTION_SAFE", "evidence_and_novelty_doubled": "CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE", "native_runtime_doubled": "KERNEL_METHODOLOGY_CORRECTION_SAFE"}`.
- Category answers: best immediately executable CPU `KERNEL_METHODOLOGY_CORRECTION_SAFE` (68); conditional dependency `CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE` (71); conditional GPU none justified; scientifically interesting blocked `TABPFN_V2`; methodology correction `KERNEL_METHODOLOGY_CORRECTION_SAFE`.
- Full rubric/sensitivity/status trace: `reports/m32a_ranked_opportunities.json`.

## Final status rationale and model-specific statuses
- Deterministic locked precedence: BLOCKED > IMMEDIATELY_EXECUTABLE (>70, accepted runtime) > CONDITIONAL_GPU (>60) > OWNER_RUNTIME_DIAGNOSTICS (>60, local CPU feasible, runtime unverified) > CONDITIONAL_DEPENDENCY > LICENSE_OR_ASSET_CLEARANCE > PARTIAL_EXTERNAL_VERIFICATION > NO_MATERIAL_NEW_OPPORTUNITY.
- No candidate is hard-blocker-free with runtime already accepted and score >=70; no GPU candidate qualifies; CatBoost (71) is hard-blocker-free, locally CPU-feasible, license-clear and requires Owner runtime diagnostic → selected status **`M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED`**.
- Model-specific statuses are recorded separately for every model (see `m32a_ranked_opportunities.json` `model_specific_statuses`); blocked TabPFN is not classified as immediately executable.
- Governance policy clarification: **POLICY A** remains Kaggle Native Runtime First (never modify/replace/shadow native libraries); **POLICY B** allows optional compatible dependencies only with scientific justification, native compatibility, legal/competition eligibility, offline pinned provenance, independent testing and explicit Owner authorization; **POLICY C** prefers CPU with GPU only conditionally documented/justified/authorized; **POLICY D** requires exact external-model identity, license/eligibility, access, offline availability, runtime deps, data provenance, privacy/reproducibility/redistribution review. Full reassessment: `reports/m32a_governance_policy_reassessment.md`.
- Proposed M32B protocol (3 hypotheses, NOT AUTHORIZED, NOT EXECUTED): `reports/m32b_proposed_protocol.json`.

## Limitations and external verification gaps
- Public metadata only; no checkpoint weights downloaded/deserialized; no package installation/environment change; exact Kaggle Models attachment filenames/SHA-256 and attached offline wheel versions cannot be verified locally.
- Live Kaggle competition terms pages anonymous fetch returned shell HTML; local `docs/COMPETITION.md` historical summary used with limitation.
- Public notebook runtime/leaderboard performance is not reproduced or attributed; board-derived weights and transductive pipeline prevent attribution.
- No local GPU; GPU estimates based on upstream docs and historical CPU/GPU evidence only.
- Synthetic diagnostics validate formulas/APIs but cannot establish real-data survival performance; registry evidence only; trial outcome validation unavailable.

## Runtime, protected evidence and privacy
- CPU-only audit budget: wall 3600 s, max threads 4, target RSS <2 GiB, hard ceiling 10 GiB; no dependency installation, no real-patient training, no checkpoint download. Measured wall time and peak RSS are recorded in `reports/m32a_runtime_resources.json` (non-deterministic run telemetry) and in the final completion report.
- Protected evidence status `PASS`: raw CSVs 19/19 unchanged; M9.4B 4/4 verified hash-only; third-party notebooks 3/3 unchanged/untracked; existing local checkpoint fingerprints unchanged; no root `submission.csv`; privacy scan standalone 16-hex clean.
- Implementation fingerprint files: 7 files under `src/novartis_pfs/m32a/`.

## Exact standalone Kaggle native runtime diagnostic script (deliverable `reports/m32a_kaggle_native_runtime_diagnostic.py`)
The script below is read-only, standalone, human-readable and performs no installs/downloads/data/model fitting/network/credentials/config changes. Owner should copy/run it manually in the target Kaggle environment and return the JSON output for Architect review.

```python
#!/usr/bin/env python3
"""Read-only runtime diagnostic for Kaggle/local dependency reassessment (M32A).

This script performs package/environment inspection only. It is standalone and
human-readable. It does not install, download, fit models, read competition data,
access the network, read credentials or modify configuration. It prints one JSON
object to stdout. Run it manually in the target Kaggle notebook or local shell.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import sys
from pathlib import Path

TARGET_MODULES = [
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "xgboost",
    "catboost",
    "torch",
    "tabpfn",
    "survivalpfn",
    "tabicl",
    "mitra_finetune",
    "tabdpt",
    "tabfm",
    "limix",
    "ldm_limix",
    "sap_rpt_1_oss",
    "survfm",
    "carte",
]

EXPECTED_DISTRIBUTIONS = {
    "numpy": ["numpy"],
    "scipy": ["scipy"],
    "pandas": ["pandas"],
    "sklearn": ["scikit-learn"],
    "xgboost": ["xgboost", "xgboost-cpu"],
    "catboost": ["catboost"],
    "torch": ["torch"],
    "tabpfn": ["tabpfn"],
    "survivalpfn": ["survivalpfn"],
    "tabicl": ["tabicl"],
    "mitra_finetune": ["mitra-finetune"],
    "tabdpt": ["tabdpt"],
    "tabfm": ["tabfm"],
    "limix": ["ldm-limix", "limix"],
    "ldm_limix": ["ldm-limix", "limix"],
    "sap_rpt_1_oss": ["sap-rpt-1-oss", "sap_rpt_1_oss"],
    "survfm": ["survfm-rmst", "survfm"],
    "carte": ["carte-ai", "carte"],
}

API_CHECKS = {
    "numpy": ["__version__", "asarray", "linalg.eigh", "linalg.svd", "isfinite"],
    "scipy": ["__version__", "linalg.eigh", "optimize.minimize", "special.ndtri", "stats"],
    "pandas": ["__version__", "DataFrame", "read_csv"],
    "sklearn": [
        "__version__",
        "ExtraTreesRegressor",
        "HistGradientBoostingRegressor",
        "SVR",
        "Ridge",
    ],
    "xgboost": ["__version__", "XGBRegressor", "XGBClassifier", "XGBRanker"],
    "catboost": ["__version__", "CatBoostRegressor", "CatBoostClassifier"],
    "torch": ["__version__", "tensor", "cuda.is_available", "cuda.device_count"],
    "tabpfn": ["TabPFNRegressor", "TabPFNClassifier", "constants.ModelVersion"],
    "survivalpfn": ["SurvivalEstimator"],
    "tabicl": ["TabICLRegressor", "TabICLClassifier"],
    "mitra_finetune": ["MitraFinetune"],
    "tabdpt": ["TabDPTRegressor", "TabDPTClassifier"],
    "tabfm": [],
    "limix": [],
    "ldm_limix": [],
    "sap_rpt_1_oss": [],
    "survfm": [],
    "carte": [],
}


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def _installed_distributions() -> list[dict[str, str | None]]:
    rows = []
    for dist in importlib.metadata.distributions():
        name = None
        try:
            name = dist.metadata.get("Name")
        except Exception:
            name = None
        rows.append({
            "name": name or getattr(dist, "name", None),
            "normalized_name": _normalize_dist_name(name or getattr(dist, "name", "")),
            "version": getattr(dist, "version", None),
        })
    rows.sort(key=lambda r: (str(r["normalized_name"]), str(r["name"])))
    return rows


def _resolve_api(obj, dotted: str) -> bool:
    cur = obj
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return False
        cur = getattr(cur, part)
    return True


def _inspect_module(module_name: str, dist_rows: list[dict[str, str | None]]) -> dict:
    info = {
        "module": module_name,
        "discoverable": False,
        "imported": False,
        "version": None,
        "module_path": None,
        "origin": None,
        "import_error_type": None,
        "import_error_message": None,
        "matching_distributions": [],
        "missing_distribution": False,
        "ambiguous_distribution": False,
        "apis": {},
    }
    try:
        spec = importlib.util.find_spec(module_name)
    except Exception as exc:
        info["import_error_type"] = type(exc).__name__
        info["import_error_message"] = str(exc)[:300]
        spec = None
    expected = {_normalize_dist_name(x) for x in EXPECTED_DISTRIBUTIONS.get(module_name, [module_name])}
    matches = [d for d in dist_rows if d["normalized_name"] in expected]
    info["matching_distributions"] = [{"name": d["name"], "version": d["version"]} for d in matches]
    info["missing_distribution"] = len(matches) == 0
    info["ambiguous_distribution"] = len(matches) > 1
    if spec is None:
        return info
    info["discoverable"] = True
    info["origin"] = getattr(spec, "origin", None)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        info["import_error_type"] = type(exc).__name__
        info["import_error_message"] = str(exc)[:300]
        return info
    info["imported"] = True
    version = getattr(module, "__version__", None)
    if version is None and len(matches) == 1:
        version = matches[0]["version"]
    info["version"] = str(version) if version is not None else None
    try:
        info["module_path"] = getattr(module, "__file__", None)
    except Exception:
        info["module_path"] = None
    for dotted in API_CHECKS.get(module_name, []):
        try:
            info["apis"][dotted] = bool(_resolve_api(module, dotted))
        except Exception:
            info["apis"][dotted] = False
    if module_name == "torch":
        try:
            info["torch_cuda_available"] = bool(module.cuda.is_available())
            info["torch_cuda_device_count"] = int(module.cuda.device_count())
        except Exception as exc:
            info["torch_cuda_error_type"] = type(exc).__name__
            info["torch_cuda_error_message"] = str(exc)[:300]
    return info


def _cpu_memory_info() -> dict:
    out = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "platform_machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "sensitive_host_identifiers_omitted": True,
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        models = [line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.lower().startswith("model name")]
        if models:
            out["cpu_model"] = models[0]
    except Exception:
        out["cpu_model"] = None
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        total = None
        available = None
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                available = int(line.split()[1])
        out["mem_total_kib"] = total
        out["mem_available_kib"] = available
    except Exception:
        out["mem_total_kib"] = None
        out["mem_available_kib"] = None
    try:
        nvidia_nodes = sorted(p.name for p in Path("/dev").glob("nvidia*"))
    except Exception:
        nvidia_nodes = []
    out["nvidia_device_nodes"] = nvidia_nodes
    out["nvidia_device_nodes_present"] = bool(nvidia_nodes)
    return out


def main() -> int:
    dist_rows = _installed_distributions()
    modules = {}
    for name in TARGET_MODULES:
        modules[name] = _inspect_module(name, dist_rows)
    result = {
        "schema_version": "m32a-kaggle-native-runtime-diagnostic-v1",
        "read_only": True,
        "no_install_download_network_model_fit_or_config_change": True,
        "python_executable_kind": "venv_or_system_path_reported_without_hostname",
        "environment": _cpu_memory_info(),
        "installed_distributions": dist_rows,
        "modules": modules,
        "missing_modules": sorted(k for k, v in modules.items() if not v["imported"]),
        "import_errors": {
            k: {
                "type": v["import_error_type"],
                "message": v["import_error_message"],
            }
            for k, v in modules.items()
            if v["import_error_type"] is not None
        },
        "ambiguous_distributions": {
            k: v["matching_distributions"]
            for k, v in modules.items()
            if v["ambiguous_distribution"]
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```
