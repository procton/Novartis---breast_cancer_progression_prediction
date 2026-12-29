"""M26X development-only population access (read-only helper).

Uses the *established* project interface ``build_validation_splits`` to obtain the
frozen 974-patient development membership.  Confirmation IDs are never retained,
printed, or used to select rows: only ``development_ids`` is kept, and every table is
filtered to it immediately after loading.  Confirmation outcomes are never inspected.

Nothing here writes patient-level data outside ignored ``artifacts/m26x/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.validation.splits import build_validation_splits, load_validation_config

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
SUPP = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]


class DevPopulation:
    """Development-only view: main table, supplementary tables, 15 frozen outer folds."""

    def __init__(self) -> None:
        cfg = load_validation_config(REPO / "configs" / "m3_validation.json")
        bundle = build_validation_splits(DATA, cfg)
        dev_ids = frozenset(bundle.confirmation.development_ids)
        # Keep only what is needed from the bundle; drop confirmation membership.
        self.folds = []
        for rep in bundle.repeats:
            for fold in rep.folds:
                self.folds.append(
                    {
                        "repeat_seed": int(rep.repeat_seed),
                        "outer_fold": int(fold.outer_fold),
                        "train_ids": frozenset(fold.training_ids),
                        "val_ids": frozenset(fold.validation_ids),
                    }
                )
        del bundle
        train = load_table(DATA / "train.csv")
        train = train[train["USUBJID"].isin(dev_ids)].reset_index(drop=True)
        assert len(train) == 974, len(train)
        self.main = train
        self.ids = list(train["USUBJID"])
        self.supp = {}
        for name in SUPP:
            tab = load_table(DATA / "train" / f"{name}.csv")
            self.supp[name] = tab[tab["USUBJID"].isin(dev_ids)].reset_index(drop=True)
        t = pd.to_numeric(train["PROGRESSDAY"]).to_numpy(float)
        e = pd.to_numeric(train["PROGRESS"]).to_numpy(int)
        assert int(e.sum()) == 515 and int((1 - e).sum()) == 459
        self.time = t
        self.event = e
        for f in self.folds:
            assert f["train_ids"] <= dev_ids and f["val_ids"] <= dev_ids
        assert len(self.folds) == 15

    def numeric(self, col: str) -> np.ndarray:
        return pd.to_numeric(self.main[col].replace("", np.nan), errors="coerce").to_numpy(float)


if __name__ == "__main__":
    dp = DevPopulation()
    print(json.dumps({"n": len(dp.ids), "events": int(dp.event.sum()), "folds": len(dp.folds)}))
