"""Synthetic population generation, calibration and preprocessing for M27A.

All data are synthetic. The outcome-generating nuisance parameters are calibrated
on a separate deterministic calibration population, never on evaluation outcomes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit

from .config import seed_for
from .cox import comparable_pair_count, harrell_c

TARGET_EVENT_FRACTION = 515.0 / 974.0
TARGET_CENSORED_FRACTION = 459.0 / 974.0


def _stream(cfg: dict[str, Any], name: str) -> int:
    streams = cfg["random_seeds"]["streams"]
    if name not in streams:
        raise KeyError(f"unknown seed stream: {name}")
    return int(streams[name])


def _equicorr(d: int, rho: float) -> np.ndarray:
    if d <= 0:
        raise ValueError("block dimension must be positive")
    if d == 1:
        return np.ones((1, 1), dtype=np.float64)
    C = np.full((d, d), float(rho), dtype=np.float64)
    np.fill_diagonal(C, 1.0)
    return C


def _cholesky_psd(C: np.ndarray) -> np.ndarray:
    # Ensure positive definiteness for feasible configured correlations.
    vals, vecs = np.linalg.eigh(C)
    if np.min(vals) <= 1e-10:
        vals = np.maximum(vals, 1e-10)
        C = (vecs * vals) @ vecs.T
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)
    return np.linalg.cholesky(C)


def _calibration_times(
    S: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    *,
    theta: float,
    shape: float,
    scale: float,
    censoring_scale: float,
    rounded: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T_raw = scale * (-np.log(np.maximum(U, 1e-300)) / np.exp(theta * S)) ** (1.0 / shape)
    C_raw = -censoring_scale * np.log(np.maximum(V, 1e-300))
    event = (T_raw <= C_raw).astype(np.int8)
    obs_raw = np.minimum(T_raw, C_raw)
    if rounded:
        obs = np.maximum(1.0, np.rint(obs_raw))
    else:
        obs = np.maximum(1e-9, obs_raw)
    return obs, event, T_raw


def calibrate_shape(
    cfg: dict[str, Any],
    shape: float,
    *,
    target_concordance: float | None = None,
    target_event_fraction: float | None = None,
) -> dict[str, Any]:
    """Calibrate theta and censoring scale on an independent synthetic population."""
    pop = cfg["population"]
    n_cal = int(pop["calibration_population_n"])
    stream = _stream(cfg, pop["calibration_population_seed_stream"])
    target_c = float(pop["target_baseline_concordance"] if target_concordance is None else target_concordance)
    target_e = float(pop["target_event_fraction"] if target_event_fraction is None else target_event_fraction)
    scale = float(pop["weibull_scale_initial_days"])
    rng = np.random.default_rng(seed_for(stream, "calibration_population", f"shape={shape}"))
    S = rng.normal(size=n_cal)
    U = rng.random(n_cal)
    V = rng.random(n_cal)

    def solve_censor_scale(theta: float) -> float:
        lo, hi = 10.0, 200000.0
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            _, e, _ = _calibration_times(
                S, U, V, theta=theta, shape=shape, scale=scale,
                censoring_scale=mid, rounded=True,
            )
            frac = float(np.mean(e))
            if frac < target_e:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def eval_theta(theta: float) -> tuple[float, float, float]:
        cs = solve_censor_scale(theta)
        obs, e, _ = _calibration_times(
            S, U, V, theta=theta, shape=shape, scale=scale,
            censoring_scale=cs, rounded=True,
        )
        c = harrell_c(obs, e, S)
        return float(c), float(np.mean(e)), float(cs)

    lo_t, hi_t = 0.0, 3.0
    for _ in range(18):
        mid = 0.5 * (lo_t + hi_t)
        c_val, _, _ = eval_theta(mid)
        if c_val < target_c:
            lo_t = mid
        else:
            hi_t = mid
    theta = 0.5 * (lo_t + hi_t)
    c_val, e_frac, cs = eval_theta(theta)
    # Evaluate continuous-time control with same parameters.
    obs_cont, e_cont, _ = _calibration_times(
        S, U, V, theta=theta, shape=shape, scale=scale, censoring_scale=cs, rounded=False,
    )
    c_cont = harrell_c(obs_cont, e_cont, S)
    obs_int, e_int, _ = _calibration_times(
        S, U, V, theta=theta, shape=shape, scale=scale, censoring_scale=cs, rounded=True,
    )
    # Tied-event frequency: fraction of all event pairs? Report tied event-time rate
    # as proportion of events sharing an integer time with another event.
    ev_times = obs_int[e_int == 1]
    if ev_times.size:
        _, counts = np.unique(ev_times, return_counts=True)
        event_tie_rate = float(1.0 - np.sum(counts == 1) / counts.sum())
        max_tie_group = int(np.max(counts))
    else:
        event_tie_rate = 0.0
        max_tie_group = 0
    return {
        "schema_version": "m27a-population-calibration-v1",
        "shape": float(shape),
        "theta": float(theta),
        "weibull_scale_days": float(scale),
        "censoring_exponential_scale_days": float(cs),
        "target_baseline_concordance": target_c,
        "target_event_fraction": target_e,
        "calibration_population_n": int(n_cal),
        "calibration_seed_stream": stream,
        "calibration_seed_used": int(seed_for(stream, "calibration_population", f"shape={shape}")),
        "achieved_event_fraction_integer_days": e_frac,
        "achieved_censoring_fraction_integer_days": float(1.0 - e_frac),
        "achieved_baseline_concordance_integer_days": c_val,
        "achieved_baseline_concordance_continuous_time": float(c_cont),
        "achieved_event_fraction_continuous_time": float(np.mean(e_cont)),
        "event_tie_rate_integer_days": event_tie_rate,
        "max_event_tie_group": max_tie_group,
        "baseline_concordance_abs_error": float(abs(c_val - target_c)),
        "event_fraction_abs_error": float(abs(e_frac - target_e)),
        "calibration_converged": bool(abs(c_val - target_c) <= 0.02 and abs(e_frac - target_e) <= 0.02),
    }


def calibrate_population(cfg: dict[str, Any]) -> dict[str, Any]:
    primary = calibrate_shape(cfg, float(cfg["population"]["weibull_shape_primary"]))
    diagnostics = {
        str(float(shape)): calibrate_shape(cfg, float(shape))
        for shape in cfg["population"].get("weibull_shapes_diagnostic", [])
    }
    return {
        "schema_version": "m27a-population-calibration-registry-v1",
        "primary": primary,
        "alternative_shapes": diagnostics,
        "calibration_population_independent_of_evaluation": True,
        "no_favorable_evaluation_selection": True,
    }


def _baseline_score_and_features(
    n: int,
    cfg: dict[str, Any],
    rng_cov: np.random.Generator,
    scenario: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None]:
    family = str(scenario.get("family", ""))
    if family in ("N3", "N3_recovery") or scenario.get("use_baseline_features"):
        base_cfg = cfg["population"]["baseline_covariates_for_estimated_score"]
        p = int(base_cfg["p"])
        B = rng_cov.normal(size=(n, p))
        w = np.asarray(base_cfg["standardized_true_weights"], dtype=np.float64)
        if w.size != p:
            raise ValueError("baseline weight count mismatch")
        w = w / np.linalg.norm(w)
        S = B @ w
        return S, B
    return rng_cov.normal(size=n), None


def _generate_block(
    n: int,
    S: np.ndarray,
    cfg: dict[str, Any],
    scenario: dict[str, Any],
    rng_cov: np.random.Generator,
    rng_signal: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return complete block Z, conditional innovation E, and linear signal vector gamma_E.

    Convention: Z = r*S + sqrt(1-r^2)*E for ordinary blocks (with E covariance C),
    so the conditional linear-predictor variance of a gamma_E direction is
    gamma_E' C gamma_E when the coefficient on Z is gamma_E / sqrt(1-r^2).
    For the nonlinear-baseline N7 stress, Z is correlated with the unmodelled
    quadratic baseline component instead.
    """
    family = str(scenario.get("family", ""))
    dim = int(scenario.get("dim", 1))
    d_eff = max(1, dim)
    r = float(scenario.get("score_correlation", 0.0))
    within = float(scenario.get("within_block_correlation", 0.0))
    C = _equicorr(d_eff, within)
    L = _cholesky_psd(C)
    noise = rng_cov.normal(size=(n, d_eff))
    E = noise @ L.T
    if family == "N7" or scenario.get("nonlinear_dependence"):
        Z = (r * (S * S - 1.0) / np.sqrt(2.0))[:, None] + np.sqrt(max(0.0, 1.0 - r * r)) * E
    elif family == "N8_recover":
        # Handled by explicit omitted latent variable path below.
        Z = E
    else:
        Z = r * S[:, None] + np.sqrt(max(0.0, 1.0 - r * r)) * E
    pattern = str(scenario.get("signal_pattern", "one_active"))
    g = float(scenario.get("effect_size", scenario.get("signal_strength", 0.0)))
    gamma_E = np.zeros(d_eff, dtype=np.float64)
    nonlinear_lp = np.zeros(n, dtype=np.float64)
    if g != 0.0 and pattern not in ("none", "null"):
        if pattern == "one_active":
            gamma_E[0] = g
        elif pattern == "distributed_weak":
            v = np.ones(d_eff)
            scale_v = np.sqrt(float(v @ C @ v))
            gamma_E = g * v / scale_v
        elif pattern == "correlated_active":
            v = np.zeros(d_eff)
            v[0] = 1.0
            if d_eff > 1:
                v[1] = 1.0
            scale_v = np.sqrt(float(v @ C @ v))
            gamma_E = g * v / scale_v
        elif pattern == "redundant_columns":
            v = np.zeros(d_eff)
            v[0] = 1.0
            scale_v = np.sqrt(float(v @ C @ v))
            gamma_E = g * v / scale_v
            if d_eff > 1:
                Z[:, -1] = Z[:, 0]
                E[:, -1] = E[:, 0]
        elif pattern == "opposing_signs":
            v = np.ones(d_eff)
            if d_eff > 1:
                v[1::2] = -1.0
            scale_v = np.sqrt(float(v @ C @ v))
            gamma_E = g * v / scale_v
        elif pattern == "missingness_associated":
            gamma_E[0] = g
        elif pattern == "weak_nonlinear":
            v = np.zeros(d_eff)
            v[0] = 1.0
            if d_eff > 1:
                v[1] = 1.0
            scale_v = np.sqrt(float(v @ C @ v))
            gamma_E = g * v / scale_v
            nonlinear_lp = 0.5 * g * ((E[:, 0] ** 2 - 1.0) / np.sqrt(2.0))
        elif pattern == "pure_interaction":
            if d_eff >= 2:
                interaction = (E[:, 0] * E[:, 1] - float(C[0, 1])) / np.sqrt(max(1e-12, 1.0 + C[0, 1] ** 2))
                nonlinear_lp = g * interaction
            else:
                nonlinear_lp = g * ((E[:, 0] ** 2 - 1.0) / np.sqrt(2.0))
        else:
            raise ValueError(f"unknown signal pattern: {pattern}")
    signal_lp = E @ gamma_E + nonlinear_lp
    if pattern == "pure_interaction":
        # no linear coefficient, true linear part is zero
        gamma_E = np.zeros(d_eff, dtype=np.float64)
    return Z, E, gamma_E


def generate_dataset(
    cfg: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
    replicate: int,
    *,
    n_override: int | None = None,
    continuous: bool = False,
) -> dict[str, Any]:
    """Generate one deterministic synthetic survival dataset."""
    scenario_id = str(scenario.get("id", "unnamed"))
    n = int(cfg["population"]["n"] if n_override is None else n_override)
    shape = float(params["shape"])
    theta = float(params["theta"])
    scale = float(params["weibull_scale_days"])
    cens_scale = float(params["censoring_exponential_scale_days"])
    rng_cov = np.random.default_rng(seed_for(_stream(cfg, "covariates"), scenario_id, replicate))
    rng_time = np.random.default_rng(seed_for(_stream(cfg, "event_times"), scenario_id, replicate))
    rng_cens = np.random.default_rng(seed_for(_stream(cfg, "censoring_times"), scenario_id, replicate))
    rng_miss = np.random.default_rng(seed_for(_stream(cfg, "missingness"), scenario_id, replicate))
    rng_sig = np.random.default_rng(seed_for(_stream(cfg, "signal_injection"), scenario_id, replicate))

    S_true, B = _baseline_score_and_features(n, cfg, rng_cov, scenario)
    family = str(scenario.get("family", ""))
    sid = str(scenario_id)
    Z_complete, E, gamma_E = _generate_block(n, S_true, cfg, scenario, rng_cov, rng_sig)
    total_dim = Z_complete.shape[1]
    r = float(scenario.get("score_correlation", 0.0))
    gamma_Z = gamma_E / np.sqrt(max(1e-12, 1.0 - r * r)) if r < 1.0 else gamma_E

    signal_lp = E @ gamma_E
    if str(scenario.get("signal_pattern", "one_active")) == "pure_interaction":
        # Recreate nonlinear interaction term exactly as in _generate_block.
        C = _equicorr(total_dim, float(scenario.get("within_block_correlation", 0.0)))
        if total_dim >= 2:
            interaction = (E[:, 0] * E[:, 1] - float(C[0, 1])) / np.sqrt(max(1e-12, 1.0 + C[0, 1] ** 2))
        else:
            interaction = (E[:, 0] ** 2 - 1.0) / np.sqrt(2.0)
        g = float(scenario.get("effect_size", scenario.get("signal_strength", 0.0)))
        signal_lp = g * interaction
    elif str(scenario.get("signal_pattern", "one_active")) == "weak_nonlinear":
        g = float(scenario.get("effect_size", scenario.get("signal_strength", 0.0)))
        # _generate_block stored the linear component in gamma_E and a quadratic component.
        # Add the quadratic component explicitly (half of g times standardized square).
        signal_lp = E @ gamma_E + 0.5 * g * ((E[:, 0] ** 2 - 1.0) / np.sqrt(2.0))

    omitted_lp = np.zeros(n, dtype=np.float64)
    if sid in ("N8_acq_recovers_omitted", "N3_recovery_candidate"):
        rng_om = np.random.default_rng(seed_for(_stream(cfg, "covariates"), scenario_id, replicate, "omitted"))
        if sid == "N3_recovery_candidate" and B is not None:
            # Omitted baseline covariate is B[:, 2]; the imperfect baseline model
            # will use only B[:, :2] so the candidate recovers omitted information.
            U = 0.65 * B[:, 2] + 0.76 * rng_om.normal(size=n)
            omitted_lp = 0.50 * B[:, 2]
            Z_complete = B[:, 2:3].copy()
            E = Z_complete.copy()
            total_dim = 1
        else:
            U = rng_om.normal(size=n)
            omitted_lp = float(scenario.get("omitted_effect", 0.45)) * U
            Z_complete = 0.7 * U[:, None] + np.sqrt(1.0 - 0.49) * E
        signal_lp = np.zeros(n, dtype=np.float64)
        gamma_Z = np.zeros(Z_complete.shape[1])
    elif sid == "N8_acq_pure":
        Z_complete = rng_cov.normal(size=(n, total_dim))
        E = Z_complete.copy()
        signal_lp = np.zeros(n)
        gamma_Z = np.zeros(total_dim)
    elif sid == "N8_acq_severity_correlated":
        Z_complete = 0.5 * S_true[:, None] + np.sqrt(0.75) * E
        signal_lp = np.zeros(n)
        gamma_Z = np.zeros(total_dim)

    eta = theta * S_true + signal_lp + omitted_lp
    if family == "N7":
        nonlinear_coef = float(scenario.get("nonlinear_coefficient", 0.7))
        eta = eta + nonlinear_coef * ((S_true * S_true - 1.0) / np.sqrt(2.0))

    if family == "N6":
        # Time-varying baseline effect generated by piecewise-exponential hazards.
        beta_nonph = float(scenario.get("nonph_effect_coefficient", 0.6))
        tau = 600.0
        base_rate = 1.0 / scale
        h1 = base_rate * np.exp(theta * (1.0 + beta_nonph) * S_true)
        h2 = base_rate * np.exp(theta * (1.0 - beta_nonph) * S_true)
        e1 = rng_time.exponential(scale=1.0 / np.maximum(h1, 1e-12))
        t_event = np.where(e1 <= tau, e1, tau + rng_time.exponential(scale=1.0 / np.maximum(h2, 1e-12)))
    else:
        U_ev = rng_time.random(n)
        t_event = scale * (-np.log(np.maximum(U_ev, 1e-300)) / np.exp(eta)) ** (1.0 / shape)

    # Censoring mechanism.
    if family in ("N5",):
        coef = scenario.get("censoring_coefficients", {"baseline": 0.7, "block": 0.7})
        a_s = float(coef.get("baseline", 0.0))
        a_z = float(coef.get("block", 0.0))
        z_for_cens = Z_complete[:, 0] if Z_complete.shape[1] else 0.0
        rate_factor = np.exp(a_s * S_true + a_z * z_for_cens)
        t_cens = rng_cens.exponential(scale=cens_scale / np.maximum(rate_factor, 1e-12))
    elif scenario.get("censoring_block_coefficient") is not None or sid == "N8_acq_informative_censoring":
        b = float(scenario.get("censoring_block_coefficient", 0.7))
        z_for_cens = Z_complete[:, 0] if Z_complete.shape[1] else 0.0
        rate_factor = np.exp(0.5 * S_true + b * z_for_cens)
        t_cens = rng_cens.exponential(scale=cens_scale / np.maximum(rate_factor, 1e-12))
    else:
        t_cens = rng_cens.exponential(scale=cens_scale, size=n)

    event = (t_event <= t_cens).astype(np.int8)
    t_obs_raw = np.minimum(t_event, t_cens)
    if continuous:
        t_obs = np.maximum(1e-9, t_obs_raw)
    else:
        t_obs = np.maximum(1.0, np.rint(t_obs_raw))

    # Missingness masks (True means observed; False means missing).
    mask = np.ones_like(Z_complete, dtype=bool)
    mech = scenario.get("missing_mechanism")
    if mech is None and family == "N4":
        mech = "mcar"
    if mech in ("perturbation",):
        # Perturbation only (permutation comparison) starts complete.
        mech = None
    if mech is not None:
        if mech == "mcar":
            p = float(scenario.get("missing_probability", 0.20))
            mask = rng_miss.random(Z_complete.shape) >= p
        elif mech == "mar_severity":
            p_max = float(scenario.get("missing_probability_max", 0.35))
            p_i = p_max * expit(-0.3 + 1.0 * S_true)
            p_i = np.clip(p_i, 0.0, min(0.8, p_max))
            mask = rng_miss.random(Z_complete.shape) >= p_i[:, None]
        elif mech == "mar_treatment":
            p_max = float(scenario.get("missing_probability_max", 0.35))
            trt = rng_miss.random(n) < expit(0.5 * S_true)
            p_i = p_max * expit(-0.4 + 1.2 * trt.astype(float))
            p_i = np.clip(p_i, 0.0, min(0.8, p_max))
            mask = rng_miss.random(Z_complete.shape) >= p_i[:, None]
        else:
            raise ValueError(f"unknown missingness mechanism: {mech}")

    Z_missing = Z_complete.copy()
    Z_missing[~mask] = np.nan

    return {
        "scenario_id": scenario_id,
        "family": family,
        "replicate": int(replicate),
        "n": int(n),
        "time": t_obs,
        "event": event,
        "S_true": S_true,
        "baseline_features": B,
        "Z_true": Z_complete,
        "Z_observed": Z_missing,
        "missing_mask": mask,
        "gamma_Z_true": gamma_Z,
        "gamma_E_true": gamma_E,
        "signal_lp": signal_lp,
        "omitted_lp": omitted_lp,
        "eta": eta,
        "continuous_time": bool(continuous),
        "shape": shape,
        "theta": theta,
        "censoring_scale_days": cens_scale,
        "weibull_scale_days": scale,
    }


def oracle_preprocess_with_indicators(
    Z_observed: np.ndarray,
    missing_mask: np.ndarray | None = None,
    *,
    fixed_median: float = 0.0,
    include_indicators: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Outcome-free fixed-median preprocessing with explicit indicators.

    Used only in oracle synthetic scenarios where the population median is known;
    not used for the train/test isolation claims of Methods C/D.
    """
    Z = np.asarray(Z_observed, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    n, d = Z.shape
    if missing_mask is None:
        mask = np.isfinite(Z)
    else:
        mask = np.asarray(missing_mask, dtype=bool)
    Z_imp = np.where(mask, Z, fixed_median)
    columns = [Z_imp]
    indicator_names: list[int] = []
    if include_indicators:
        for j in range(d):
            # Include indicator only if the column is specified as potentially
            # missing in this design; all configured block columns are eligible.
            ind = (~mask[:, j]).astype(np.float64)
            # Ensure a fixed predeclared column exists; constant all-zero columns
            # are removed deterministically by structural rank and reported.
            columns.append(ind[:, None])
            indicator_names.append(j)
    X = np.column_stack(columns)
    meta = {
        "median": float(fixed_median),
        "input_dim": int(d),
        "output_dim": int(X.shape[1]),
        "indicator_source_columns": indicator_names,
        "trained_on_evaluation_outcomes": False,
        "fixed_population_median_oracle_synthetic_only": True,
        "missing_fraction": float(np.mean(~mask)),
        "missing_fraction_by_column": [float(np.mean(~mask[:, j])) for j in range(d)],
    }
    return X, meta


def fit_train_only_block_preprocessor(
    Z_train: np.ndarray,
    *,
    add_indicators: bool = True,
) -> dict[str, Any]:
    """Fit medians/scales/indicator decisions on training rows only."""
    Ztr = np.asarray(Z_train, dtype=np.float64)
    if Ztr.ndim == 1:
        Ztr = Ztr.reshape(-1, 1)
    n, d = Ztr.shape
    medians = np.zeros(d)
    means = np.zeros(d)
    stds = np.ones(d)
    col_indicator: list[bool] = []
    for j in range(d):
        finite = np.isfinite(Ztr[:, j])
        if not np.any(finite):
            medians[j] = 0.0
        else:
            medians[j] = float(np.median(Ztr[finite, j]))
        imp = np.where(finite, Ztr[:, j], medians[j])
        means[j] = float(np.mean(imp))
        sd = float(np.std(imp, ddof=0))
        stds[j] = sd if sd > 1e-12 else 1.0
        col_indicator.append(bool(np.any(~finite)))
    return {
        "medians": medians.tolist(),
        "means": means.tolist(),
        "stds": stds.tolist(),
        "add_indicators": bool(add_indicators),
        "indicator_columns": [j for j, flag in enumerate(col_indicator) if flag and add_indicators],
        "fit_rows": int(n),
        "fit_columns": int(d),
    }


def apply_train_only_block_preprocessor(
    preprocessor: dict[str, Any],
    Z: np.ndarray,
) -> np.ndarray:
    Zarr = np.asarray(Z, dtype=np.float64)
    if Zarr.ndim == 1:
        Zarr = Zarr.reshape(-1, 1)
    d = Zarr.shape[1]
    med = np.asarray(preprocessor["medians"], dtype=np.float64)
    means = np.asarray(preprocessor["means"], dtype=np.float64)
    stds = np.asarray(preprocessor["stds"], dtype=np.float64)
    if d != med.size:
        raise ValueError("preprocessor dimension mismatch")
    finite = np.isfinite(Zarr)
    imp = np.where(finite, Zarr, med[None, :])
    scaled = (imp - means[None, :]) / stds[None, :]
    cols = [scaled]
    for j in preprocessor.get("indicator_columns", []):
        ind = (~finite[:, j]).astype(np.float64)
        # Center/scale indicator using training-only distribution if available;
        # the simplest stable fixed coding is raw 0/1 and it is counted in rank.
        cols.append(ind[:, None])
    return np.column_stack(cols)


def achieved_dataset_metrics(dataset: dict[str, Any]) -> dict[str, Any]:
    t = np.asarray(dataset["time"], dtype=np.float64)
    e = np.asarray(dataset["event"], dtype=np.int8)
    S = np.asarray(dataset["S_true"], dtype=np.float64)
    Z = np.asarray(dataset["Z_true"], dtype=np.float64)
    mask = np.asarray(dataset["missing_mask"], dtype=bool)
    n = int(t.size)
    event_frac = float(np.mean(e))
    baseline_c = harrell_c(t, e, S)
    # Feature correlation with baseline (max absolute over block columns).
    corrs = []
    for j in range(Z.shape[1]):
        if np.std(Z[:, j]) > 0 and np.std(S) > 0:
            corrs.append(abs(float(np.corrcoef(S, Z[:, j])[0, 1])))
    if Z.shape[1] > 1:
        conditional_cov = np.cov(Z.T, ddof=0) - np.outer([np.cov(S, Z[:, j], ddof=0)[0, 1] / np.var(S) for j in range(Z.shape[1])], [np.cov(S, Z[:, j], ddof=0)[0, 1] / np.var(S) for j in range(Z.shape[1])]) * np.var(S)
        cond_var = float(np.mean(np.diag(conditional_cov)))
    else:
        cond_var = float(np.var(Z[:, 0]) * max(0.0, 1.0 - (corrs[0] ** 2 if corrs else 0.0)))
    ev_times = t[e == 1]
    if ev_times.size:
        _, counts = np.unique(ev_times, return_counts=True)
        tied_event_rate = float(1.0 - np.sum(counts == 1) / counts.sum())
        max_tie_group = int(np.max(counts))
    else:
        tied_event_rate = 0.0
        max_tie_group = 0
    return {
        "n": n,
        "events": int(np.sum(e)),
        "censored": int(np.sum(e == 0)),
        "event_fraction": event_frac,
        "censoring_fraction": float(1.0 - event_frac),
        "baseline_concordance": float(baseline_c),
        "tied_event_rate": tied_event_rate,
        "max_event_tie_group": max_tie_group,
        "mean_abs_feature_baseline_correlation": float(np.mean(corrs)) if corrs else 0.0,
        "max_abs_feature_baseline_correlation": float(np.max(corrs)) if corrs else 0.0,
        "mean_conditional_feature_variance": float(cond_var),
        "missing_fraction": float(np.mean(~mask)),
        "comparable_pair_count": int(comparable_pair_count(t, e)),
    }
