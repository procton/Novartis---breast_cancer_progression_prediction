"""M25R aggregate-only audit. Run from repository root with the local environment."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

from lifelines.utils import concordance_index


TABLES = {
    "train": ("train.csv", ("STAGEINITDAY",), ("USUBJID",)),
    "ECOG": ("train/ECOG.csv", ("ECOGDAY",), ("USUBJID", "ECOGDAY")),
    "VS": ("train/VS.csv", ("VSTESTDAY",), ("USUBJID", "VSTESTDAY")),
    "ECG": ("train/ECG.csv", ("ECGDAY",), ("USUBJID", "ECGDAY")),
    "QS1": ("train/QS1.csv", ("QSDAY",), ("USUBJID", "QSDAY")),
    "QS2": ("train/QS2.csv", ("QSDAY",), ("USUBJID", "QSDAY")),
    "PriorMED": (
        "train/PriorMED.csv",
        ("PTMEDSTARTDAY", "PTMEDENDDAY"),
        ("USUBJID", "PTMEDNAM", "PTMEDSTARTDAY"),
    ),
    "PriorRAD": (
        "train/PriorRAD.csv",
        ("RADIOSTARTDAY", "RADIOENDDAY"),
        ("USUBJID", "RADIOSTARTDAY"),
    ),
    "PriorSUR": (
        "train/PriorSUR.csv",
        ("SURGERYDAY",),
        ("USUBJID", "SURGERYDAY"),
    ),
}


def membership():
    config = json.loads(Path("configs/k01_calibration.json").read_text())["validation"]
    allowed = set()
    folds = []
    for fold in range(5):
        path = Path(f"artifacts/m4/m4-b86bd9ceb06b28b2/fold_B00_2027_{fold}.json")
        checkpoint = json.loads(path.read_text())
        identifiers = sorted(record["USUBJID"] for record in checkpoint["clean_predictions"])
        fingerprint = sha256(
            ("\n".join([f"m3-outer-fold-v1:2027:{fold}", *identifiers]) + "\n").encode()
        ).hexdigest()
        if fingerprint != config["outer_fold_sha256"][f"2027:{fold}"]:
            raise ValueError(f"Frozen validation membership mismatch in fold {fold}")
        if len(set(identifiers)) != len(identifiers) or allowed.intersection(identifiers):
            raise ValueError("Frozen membership has duplicate entries")
        allowed.update(identifiers)
        folds.append(set(identifiers))
    fingerprint = sha256(("\n".join(sorted(allowed)) + "\n").encode()).hexdigest()
    if (len(allowed), fingerprint) != (
        config["development_partition_size"], config["development_membership_sha256"]
    ):
        raise ValueError("Frozen development membership mismatch")
    return allowed, folds


def development_rows(filename, allowed):
    with (Path("data") / filename).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        columns = next(reader)
        index = columns.index("USUBJID")
        rows = [dict(zip(columns, row, strict=True)) for row in reader if row[index] in allowed]
    return columns, rows


def pair_indices(times, events):
    for left, right in combinations(range(len(times)), 2):
        if times[left] > times[right]:
            left, right = right, left
        if events[left] and (times[left] < times[right] or not events[right]):
            yield left, right
        elif times[left] == times[right] and events[right] and not events[left]:
            yield right, left


def concordance(times, events, risks):
    values = [
        float(risks[i] > risks[j]) + 0.5 * (risks[i] == risks[j])
        for i, j in pair_indices(times, events)
    ]
    if not values:
        raise ZeroDivisionError("No comparable pairs")
    return sum(values) / len(values)


def synthetic_metric_checks():
    cases = {
        "correct_direction": ([101, 201], [1, 0], [1, 0]),
        "reversed_direction": ([101, 201], [1, 0], [0, 1]),
        "risk_tie": ([101, 201], [1, 0], [1, 1]),
        "same_day_event_censor": ([101, 101], [0, 1], [0, 1]),
        "same_day_events_excluded": ([101, 101, 201], [1, 1, 0], [1, 1, 0]),
        "no_pairs": ([101, 201], [0, 0], [1, 0]),
    }
    rng = random.Random(25)
    for index in range(300):
        cases[f"random_{index}"] = (
            rng.choices(range(100, 105), k=12),
            rng.choices(range(2), k=12),
            rng.choices(range(4), k=12),
        )
    results = {}
    for name, (times, events, risks) in cases.items():
        try:
            expected = concordance(times, events, risks)
        except ZeroDivisionError:
            expected = None
        try:
            observed = concordance_index(times, [-risk for risk in risks], events)
        except ZeroDivisionError:
            observed = None
        if expected != observed:
            raise ValueError(f"Metric oracle disagrees on synthetic case {name}")
        if not name.startswith("random_"):
            results[name] = observed
    return {"case_count": len(cases), "named_cases": results}


def profile_raw_tables(allowed):
    output = {}
    for name, (filename, day_columns, key_columns) in TABLES.items():
        columns, rows = development_rows(filename, allowed)
        subjects = {row["USUBJID"] for row in rows}
        if name == "train" and (subjects != allowed or len(rows) != len(allowed)):
            raise ValueError("Main data do not align with frozen development membership")
        keys = Counter(tuple(row[col] for col in key_columns) for row in rows)
        dates = {}
        for col in day_columns:
            values = [float(row[col]) for row in rows if row[col].strip()]
            dates[col] = {
                "blank": len(rows) - len(values),
                "negative": sum(day < 0 for day in values),
                "day_zero": values.count(0),
                "day_99": values.count(99),
                "post_landmark": sum(day > 99 for day in values),
            }
        result = {
            "rows": len(rows),
            "patients": len(subjects),
            "patients_without_rows": len(allowed - subjects),
            "duplicate_key_groups": sum(count > 1 for count in keys.values()),
            "exact_duplicate_extra_rows": len(rows) - len({tuple(row.values()) for row in rows}),
            "days": dates,
            "columns": {},
        }
        if len(day_columns) == 2:
            start, end = day_columns
            result["end_before_start"] = sum(
                bool(row[start] and row[end]) and float(row[end]) < float(row[start])
                for row in rows
            )
        if name != "train" and not name.startswith("Prior"):
            hit = defaultdict(set)
            for row in rows:
                if row[day_columns[0]]:
                    hit[row["USUBJID"]].add(float(row[day_columns[0]]))
            result["baseline_and_followup"] = sum(
                min(days) <= 0 < max(days) <= 99 for days in hit.values()
            )
        for col in columns:
            if col == "USUBJID":
                continue
            observed = [row[col] for row in rows if row[col].strip()]
            result["columns"][col] = {
                "blank": len(rows) - len(observed),
                "distinct_observed": len(set(observed)),
                "literal_zero": observed.count("0"),
            }
        output[name] = result
    return output


def outcome_summary(allowed, folds):
    _, rows = development_rows("train.csv", allowed)
    outcomes = {
        row["USUBJID"]: (float(row["PROGRESSDAY"]), int(row["PROGRESS"]))
        for row in rows
    }
    if any(t <= 99 or event not in (0, 1) for t, event in outcomes.values()):
        raise ValueError("Invalid landmark survival outcome")
    if any(row["STUDYTYPE"] != "2" for row in rows):
        raise ValueError("Development population differs from the accepted registry-only split")
    summaries = []
    for ids in [allowed, *folds]:
        times, events = zip(*(outcomes[pid] for pid in sorted(ids)), strict=True)
        pairs = list(pair_indices(times, events))
        degree = Counter(index for pair in pairs for index in pair)
        summaries.append({
            "n": len(ids),
            "events": sum(events),
            "censored": len(ids) - sum(events),
            "days_range": [min(times), max(times)],
            "comparable_pairs": len(pairs),
            "same_day_event_censor_pairs": sum(times[i] == times[j] for i, j in pairs),
            "patients_in_pairs": len(degree),
            "pair_degree_kish_n": (2 * len(pairs)) ** 2 / sum(x ** 2 for x in degree.values()),
            "pair_pairs_sharing_patient": sum(x * (x - 1) // 2 for x in degree.values()),
        })
    return summaries


if __name__ == "__main__":
    identifiers, folds = membership()
    result = {
        "synthetic_metric": synthetic_metric_checks(),
        "raw": profile_raw_tables(identifiers),
        "development_and_2027_folds": outcome_summary(identifiers, folds),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
