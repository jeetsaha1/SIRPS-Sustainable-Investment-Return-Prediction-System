"""Expanding walk-forward splits with 63-day target purge and 5-day embargo (Section 12)."""

from typing import List, Tuple
import pandas as pd

from sirps.data.calendar import TradingCalendar


def generate_experiment_a_folds(
    df: pd.DataFrame,
    cal: TradingCalendar,
    embargo_days: int = 5,
    include_holdout_2026: bool = False,
) -> List[dict]:
    """Generate annual expanding walk-forward folds for Experiment A (2019-2025, optional 2026 holdout)."""
    years = list(range(2019, 2026))
    folds = []

    for yr in years:
        test_start = f"{yr}-01-01"
        test_end = f"{yr}-12-31"
        test_mask = (df["date"] >= test_start) & (df["date"] <= test_end)
        if not test_mask.any():
            continue
        actual_test_start = str(df.loc[test_mask, "date"].min())
        embargo_cutoff = cal.shift(actual_test_start, -embargo_days)
        if embargo_cutoff is None:
            continue

        # Core purge rule: drop training rows whose target_end_date >= actual_test_start,
        # AND enforce 5-trading-day embargo on feature date < embargo_cutoff.
        train_mask = (
            (df["date"] < embargo_cutoff)
            & (df["target_end_date"] < actual_test_start)
        )
        if train_mask.sum() < 20:
            continue

        folds.append({
            "fold_name": f"test_{yr}",
            "test_start": actual_test_start,
            "test_end": str(df.loc[test_mask, "date"].max()),
            "embargo_cutoff": embargo_cutoff,
            "train_idx": df.index[train_mask].tolist(),
            "test_idx": df.index[test_mask].tolist(),
            "is_holdout": False,
        })

    if include_holdout_2026:
        test_mask = df["date"] >= "2026-01-01"
        if test_mask.any():
            actual_test_start = str(df.loc[test_mask, "date"].min())
            embargo_cutoff = cal.shift(actual_test_start, -embargo_days)
            train_mask = (df["date"] < embargo_cutoff) & (df["target_end_date"] < actual_test_start)
            folds.append({
                "fold_name": "holdout_2026",
                "test_start": actual_test_start,
                "test_end": str(df.loc[test_mask, "date"].max()),
                "embargo_cutoff": embargo_cutoff,
                "train_idx": df.index[train_mask].tolist(),
                "test_idx": df.index[test_mask].tolist(),
                "is_holdout": True,
            })

    return folds
