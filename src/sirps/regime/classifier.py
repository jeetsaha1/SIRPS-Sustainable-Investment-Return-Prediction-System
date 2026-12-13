"""Causal NIFTY 50 Bull/Neutral/Bear regime classifier (Section 8)."""

import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, PROCESSED_DIR
from sirps.common.schemas import save_dual, validate_columns


def classify_regimes(
    mkt_df: pd.DataFrame,
    ma_short: int = 50,
    ma_long: int = 200,
    dd_window: int = 252,
    bear_dd_severe: float = -0.15,
    bear_dd_trend: float = -0.10,
    bull_dd_floor: float = -0.10,
    confirmation_days: int = 10,
    initial_state: str = "Neutral",
) -> pd.DataFrame:
    """Classify daily regimes strictly causally with confirmation persistence."""
    df = mkt_df[["date", "nifty_close"]].sort_values("date").reset_index(drop=True).copy()
    df = df.rename(columns={"nifty_close": "close"})
    df["ma50"] = df["close"].rolling(ma_short, min_periods=ma_short).mean()
    df["ma200"] = df["close"].rolling(ma_long, min_periods=ma_long).mean()
    trailing_peak = df["close"].rolling(dd_window, min_periods=dd_window).max()
    df["drawdown_252"] = (df["close"] / trailing_peak) - 1.0

    raw_regimes = []
    confirmed_regimes = []
    current_confirmed = initial_state
    candidate_state = None
    streak = 0

    for _, r in df.iterrows():
        c = r["close"]
        m50 = r["ma50"]
        m200 = r["ma200"]
        dd = r["drawdown_252"]

        if pd.isna(m50) or pd.isna(m200) or pd.isna(dd):
            raw = "Neutral"
        elif (dd <= bear_dd_severe) or (c < m200 and m50 < m200 and dd <= bear_dd_trend):
            raw = "Bear"
        elif c > m200 and m50 > m200 and dd > bull_dd_floor:
            raw = "Bull"
        else:
            raw = "Neutral"

        if raw == current_confirmed:
            candidate_state = None
            streak = 0
        else:
            if raw == candidate_state:
                streak += 1
            else:
                candidate_state = raw
                streak = 1
            if streak >= confirmation_days:
                current_confirmed = raw
                candidate_state = None
                streak = 0

        raw_regimes.append(raw)
        confirmed_regimes.append(current_confirmed)

    df["raw_regime"] = raw_regimes
    df["confirmed_regime"] = confirmed_regimes
    df["regime_code"] = df["confirmed_regime"].map({"Bear": -1, "Neutral": 0, "Bull": 1}).astype(int)
    return df


def verify_truncation_causality(mkt_df: pd.DataFrame, full_regimes: pd.DataFrame, sample_indices=None) -> bool:
    """Recompute regimes on truncated prefixes and assert exact label identity at cutoff t."""
    if sample_indices is None:
        n = len(full_regimes)
        sample_indices = [260, 500, 1000, 1500, 1550, 2000, 2500, n - 10, n - 1]
    for idx in sample_indices:
        if idx <= 0 or idx >= len(mkt_df):
            continue
        sub = mkt_df.iloc[: idx + 1].copy()
        sub_reg = classify_regimes(sub)
        full_lbl = full_regimes["confirmed_regime"].iloc[idx]
        trunc_lbl = sub_reg["confirmed_regime"].iloc[-1]
        if full_lbl != trunc_lbl:
            raise AssertionError(
                f"Regime causality violation at index {idx} ({full_regimes['date'].iloc[idx]}): "
                f"full={full_lbl} vs truncated={trunc_lbl}"
            )
    return True


def build_regime_daily() -> tuple[pd.DataFrame, dict]:
    """Compute, test, and save regime_daily plus sensitivity grid."""
    mkt_df = pd.read_parquet(INTERIM_DIR / "market_daily.parquet")
    reg = classify_regimes(mkt_df)
    validate_columns(reg, "regime_daily")
    verify_truncation_causality(mkt_df, reg)
    save_dual(reg, PROCESSED_DIR / "regime_daily")

    # Sensitivity counts (Section 8: bear thresholds -10/-15/-20, confirm 5/10/20, MA 100/200)
    sens_rows = []
    for bear_th in (-0.10, -0.15, -0.20):
        for conf in (5, 10, 20):
            for ma_l in (100, 200):
                s_df = classify_regimes(
                    mkt_df, ma_long=ma_l, bear_dd_severe=bear_th, confirmation_days=conf
                )
                vc = s_df["confirmed_regime"].value_counts().to_dict()
                episodes = int((s_df["confirmed_regime"] != s_df["confirmed_regime"].shift(1)).sum())
                sens_rows.append({
                    "bear_threshold": bear_th,
                    "confirmation_days": conf,
                    "ma_long": ma_l,
                    "bull_days": int(vc.get("Bull", 0)),
                    "neutral_days": int(vc.get("Neutral", 0)),
                    "bear_days": int(vc.get("Bear", 0)),
                    "regime_episodes": episodes,
                })
    sens_df = pd.DataFrame(sens_rows)
    save_dual(sens_df, PROCESSED_DIR / "regime_sensitivity")

    counts = reg["confirmed_regime"].value_counts().to_dict()
    episodes = {}
    for state in ("Bull", "Neutral", "Bear"):
        is_state = reg["confirmed_regime"] == state
        episodes[state] = int((is_state & ~is_state.shift(1, fill_value=False)).sum())

    return reg, {
        "rows": len(reg),
        "counts": {k: int(v) for k, v in counts.items()},
        "episodes": episodes,
        "latest_date": str(reg["date"].iloc[-1]),
        "latest_confirmed_regime": str(reg["confirmed_regime"].iloc[-1]),
    }
