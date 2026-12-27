"""M22 candidate feature assembly and preprocessing helpers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.modeling.preprocessing_m5 import (
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
)
from novartis_pfs.m19.features import make_toxicity_preprocessor as make_historical_b01_preprocessor

from .config import (
    B00, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, D01,
    BASE_COMPACT_COLUMNS,
)
from .toxicity import (
    ToxicityRepresentationFactory,
    feature_name_breadth_unpooled,
    feature_name_burden,
    feature_name_doc,
)


class M22FeatureError(RuntimeError):
    """Invalid M22 candidate feature assembly or preprocessing contract."""


BURDEN_COLS = feature_name_burden()
BREADTH_COLS = feature_name_breadth_unpooled()
DOC_COLS = feature_name_doc()
CONDITIONAL_COLS = ("m22_tox_ctc_conditional_residual", "m22_tox_sae_conditional_residual")
SVD_COLS = ("m22_tox_svd2_component_1", "m22_tox_svd2_component_2")


def block_column_names(factory: ToxicityRepresentationFactory) -> dict[str, tuple[str, ...]]:
    v = factory._state["views"]  # deterministic fitted vocabulary metadata
    from .config import VIEW_NAMES
    def view_share_names(prefix: str) -> list[str]:
        out = []
        for g in VIEW_NAMES:
            gl = g.lower()
            for name in v[g]["supported_names"]:
                idx = int(name.split("_")[1])
                out.append(f"m22_tox_{gl}_{prefix}_{idx:02d}")
            out.append(f"m22_tox_{gl}_{prefix}_rare")
            out.extend([
                f"m22_tox_{gl}_rare_breadth",
                f"m22_tox_{gl}_k_positive",
                f"m22_tox_{gl}_max_share",
                f"m22_tox_{gl}_entropy",
                f"m22_tox_{gl}_effective_breadth",
                f"m22_tox_{gl}_simpson",
                f"m22_tox_{gl}_norm_entropy",
            ])
        return out
    pool = []
    tf = []
    tfidf = []
    from .config import VIEW_NAMES
    for g in VIEW_NAMES:
        gl = g.lower()
        for name in v[g]["supported_names"]:
            idx = int(name.split("_")[1])
            pool.append(f"m22_tox_{gl}_logcount_{idx:02d}")
            tf.append(f"m22_tox_{gl}_tf_{idx:02d}")
            tfidf.append(f"m22_tox_{gl}_tfidf_{idx:02d}")
        pool.extend([f"m22_tox_{gl}_rare_mass_log1p", f"m22_tox_{gl}_rare_breadth"])
        tf.append(f"m22_tox_{gl}_tf_rare")
        tfidf.append(f"m22_tox_{gl}_tfidf_rare")
    return {
        "burden": tuple(BURDEN_COLS),
        "breadth": tuple(BREADTH_COLS),
        "pooling": tuple(pool),
        "composition": tuple(view_share_names("share")),
        "tf": tuple(tf),
        "tfidf": tuple(tfidf),
        "shrunk": tuple(view_share_names("shrunk_share")),
        "svd2": SVD_COLS,
        "conditional": CONDITIONAL_COLS,
        "doc": tuple(DOC_COLS),
    }


def candidate_new_block_names(candidate_id: str, factory: ToxicityRepresentationFactory) -> tuple[str, ...]:
    cols = block_column_names(factory)
    mapping = {
        B02: ["burden"],
        B03: ["burden", "breadth"],
        B04: ["burden", "pooling"],
        B05: ["burden", "composition"],
        B06: ["burden", "tf"],
        B07: ["burden", "tfidf"],
        B08: ["burden", "shrunk"],
        B09: ["burden", "composition", "svd2"],
        B10: ["burden", "conditional"],
        D01: ["doc"],
    }
    if candidate_id == B00:
        return ()
    if candidate_id == B01:
        raise M22FeatureError("B01 uses the historical coded definition, not the M22 factory")
    if candidate_id not in mapping:
        raise M22FeatureError(f"Unknown M22 candidate: {candidate_id}")
    out: list[str] = []
    for blk in mapping[candidate_id]:
        out.extend(cols[blk])
    return tuple(out)


def assemble_candidate_raw(
    candidate_id: str,
    base_raw: pd.DataFrame,
    blocks: Mapping[str, pd.DataFrame],
    conditional_val: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if list(base_raw.columns) != list(BASE_COMPACT_COLUMNS):
        raise M22FeatureError("Base raw compact frame columns mismatch")
    if candidate_id == B00:
        return base_raw.reset_index(drop=True).copy()
    if candidate_id == B01:
        raise M22FeatureError("B01 must be assembled from historical toxicity block")
    if candidate_id == D01:
        parts = [base_raw.reset_index(drop=True), blocks["doc"].reset_index(drop=True)]
    else:
        block_map = {
            B02: ["burden"],
            B03: ["burden", "breadth"],
            B04: ["burden", "pooling"],
            B05: ["burden", "composition"],
            B06: ["burden", "tf"],
            B07: ["burden", "tfidf"],
            B08: ["burden", "shrunk"],
            B09: ["burden", "composition", "svd2"],
            B10: ["burden"],
        }
        if candidate_id not in block_map:
            raise M22FeatureError(f"Unknown candidate {candidate_id}")
        parts = [base_raw.reset_index(drop=True)]
        for blk in block_map[candidate_id]:
            parts.append(blocks[blk].reset_index(drop=True))
        if candidate_id == B10:
            if conditional_val is None:
                raise M22FeatureError("B10 requires conditional residual frame")
            parts.append(
                conditional_val.loc[:, list(CONDITIONAL_COLS)].reset_index(drop=True)
            )
    out = pd.concat(parts, axis=1)
    if len(out) != len(base_raw):
        raise M22FeatureError("Candidate raw feature row count mismatch")
    if len(set(out.columns)) != len(out.columns):
        raise M22FeatureError(f"Duplicate raw columns for {candidate_id}")
    vals = out.to_numpy(dtype=float)
    if np.isinf(vals).any():
        raise M22FeatureError(f"Infinite values in raw candidate frame {candidate_id}")
    return out


def make_m22_preprocessor(
    candidate_id: str,
    raw_columns: Sequence[str],
    base_blocks: Mapping[str, str],
) -> M5ClinicalPreprocessor:
    """Fresh fold-local M5 preprocessor for M22 candidates B02-B10 or D01."""
    specs = m5_feature_specs()
    kinds: dict[str, str] = {}
    blocks: dict[str, str] = {}
    new_cols = []
    for col in raw_columns:
        if col in specs:
            if col not in base_blocks:
                raise M22FeatureError(f"Missing base block mapping for {col}")
            kinds[col] = str(specs[col].raw_kind)
            blocks[col] = str(base_blocks[col])
        else:
            kinds[col] = "numeric"
            blocks[col] = "m22_documentation" if candidate_id == D01 else "m22_toxicity"
            new_cols.append(col)
    if candidate_id == D01:
        acq = list(new_cols)
        if any(kinds[c] != "numeric" for c in acq):
            raise M22FeatureError("D01 diagnostic raw features must be numeric")
        if not acq:
            raise M22FeatureError("D01 acquired no diagnostic raw features")
    else:
        acq = []
    config = M5PreprocessingConfig(
        policy="clinical_value_focused",
        min_raw_support=5,
        min_encoded_support=5,
        constant_tolerance=1e-12,
        scale=True,
        winsorize_quantiles=None,
    )
    return M5ClinicalPreprocessor(
        kinds,
        list(raw_columns),
        config=config,
        feature_blocks=blocks,
        acquisition_sensitive_raw_features=acq,
        acquisition_restricted=False,
    )


def history_b01_columns() -> tuple[str, ...]:
    from novartis_pfs.m12c.features import TOX_CODED_COLUMNS, TOX_COMPACT_COLUMNS
    return tuple(BASE_COMPACT_COLUMNS) + tuple(TOX_COMPACT_COLUMNS) + tuple(TOX_CODED_COLUMNS)


def make_b01_preprocessor():
    return make_historical_b01_preprocessor()
