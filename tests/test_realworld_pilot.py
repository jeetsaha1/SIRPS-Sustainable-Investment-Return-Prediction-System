"""Automated QA and leakage test suite for the real-world SIRPS pilot pipeline."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sirps.common.paths import INTERIM_DIR, PROCESSED_DIR
from sirps.data.calendar import TradingCalendar
from sirps.regime.classifier import verify_truncation_causality
from sirps.modeling.splits import generate_experiment_a_folds


def test_trading_calendar_strictly_increasing_unique():
    cal = pd.read_parquet(INTERIM_DIR / "trading_calendar.parquet")
    assert cal["date"].is_unique
    assert cal["date"].is_monotonic_increasing
    assert len(cal) >= 3000


def test_prices_aligned_and_no_missing_matured_entries():
    px = pd.read_parquet(INTERIM_DIR / "prices_daily.parquet")
    assert px["adj_close"].notna().all()
    assert (px["adj_close"] > 0).all()
    # SUZLON had two verified authentic >25% swings in Feb 2019 (0.0% CA diff vs Yahoo);
    # all unadjusted corporate-action/demerger jumps across the 21-company universe must be zero.
    non_suzlon_jumps = px[px["large_move_flag"] & (px["company_id"] != "SUZLON")]
    assert len(non_suzlon_jumps) == 0, f"Unexpected large_move_flag rows: {non_suzlon_jumps[['company_id','date','adj_ret_1d']].to_dict('records')}"
    assert (px.loc[px["company_id"] == "SUZLON", "large_move_flag"]).sum() <= 2


def test_regime_causality_and_confirmation():
    mkt = pd.read_parquet(INTERIM_DIR / "market_daily.parquet")
    reg = pd.read_parquet(PROCESSED_DIR / "regime_daily.parquet")
    assert reg["confirmed_regime"].isin(["Bull", "Neutral", "Bear"]).all()
    assert verify_truncation_causality(mkt, reg)


def test_target_timing_and_hand_calculation():
    ds = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    px = pd.read_parquet(INTERIM_DIR / "prices_daily.parquet")
    mkt = pd.read_parquet(INTERIM_DIR / "market_daily.parquet")

    assert (ds["entry_date"] > ds["date"]).all()
    assert (ds["target_end_date"] > ds["entry_date"]).all()

    # Hand-check 5 sample rows against exact adj_close and NIFTY TRI
    px_map = px.set_index(["company_id", "date"])["adj_close"].to_dict()
    tri_map = mkt.set_index("date")["nifty_tri_close"].to_dict()

    for _, r in ds.iloc[::50].head(8).iterrows():
        p_in = px_map[(r["company_id"], r["entry_date"])]
        p_out = px_map[(r["company_id"], r["target_end_date"])]
        t_in = tri_map[r["entry_date"]]
        t_out = tri_map[r["target_end_date"]]
        expected_abs = np.log(p_out / p_in)
        expected_exc = expected_abs - np.log(t_out / t_in)
        assert np.isclose(r["y_abs"], expected_abs, atol=1e-10)
        assert np.isclose(r["y_excess"], expected_exc, atol=1e-10)


def test_point_in_time_availability_rule():
    """Verify available_date + 1 trading day <= prediction date t for all fundamentals & ESG."""
    ds = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    cal = TradingCalendar.load()

    fin_rows = ds.dropna(subset=["fin_available_date"])
    assert len(fin_rows) > 0
    for _, r in fin_rows.iterrows():
        usable = cal.shift(r["fin_available_date"], 1)
        assert usable is not None and usable <= r["date"], (
            f"Fundamental leakage at {r['company_id']} {r['date']}: avail={r['fin_available_date']}"
        )

    esg_rows = ds.dropna(subset=["esg_available_date"])
    assert len(esg_rows) > 0
    for _, r in esg_rows.iterrows():
        usable = cal.shift(r["esg_available_date"], 1)
        assert usable is not None and usable <= r["date"], (
            f"ESG leakage at {r['company_id']} {r['date']}: avail={r['esg_available_date']}"
        )


def test_esg_never_zero_filled():
    esg = pd.read_parquet(INTERIM_DIR / "esg_facts.parquet")
    nc_rows = esg[esg["status"] == "NC"]
    assert len(nc_rows) > 0
    assert nc_rows["value"].isna().all()


def test_walkforward_purge_and_embargo():
    ds = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    cal = TradingCalendar.load()
    folds = generate_experiment_a_folds(ds, cal, embargo_days=5, include_holdout_2026=True)
    assert len(folds) >= 7
    for f in folds:
        tr = ds.loc[f["train_idx"]]
        te = ds.loc[f["test_idx"]]
        assert tr["target_end_date"].max() < f["test_start"]
        assert tr["date"].max() < f["embargo_cutoff"]
        assert te["date"].min() >= f["test_start"]


def test_permuted_target_null_signal():
    """Verify permuted-target Ridge baseline yields near-zero correlation."""
    from sklearn.linear_model import Ridge
    ds = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    rng = np.random.default_rng(42)
    cols = ["ret_21d", "ret_63d", "vol_63d", "mom_12_1"]
    sub = ds.dropna(subset=cols + ["y_excess"]).copy()
    X = sub[cols].values
    y_perm = rng.permutation(sub["y_excess"].values)
    split = int(0.7 * len(sub))
    m = Ridge(alpha=100.0).fit(X[:split], y_perm[:split])
    pred = m.predict(X[split:])
    corr = np.corrcoef(pred, y_perm[split:])[0, 1]
    assert abs(corr) < 0.25


def test_company_master_entry_dates_and_price_ffill_limit():
    cm = pd.read_parquet(PROCESSED_DIR / "company_master.parquet")
    assert cm["entry_date"].notna().all(), "All companies must have documented entry_date"
    px = pd.read_parquet(INTERIM_DIR / "prices_daily.parquet")
    for _, grp in px.groupby("company_id"):
        # Max consecutive True in price_ffill_flag <= 3
        s = grp.sort_values("date")["price_ffill_flag"].astype(int)
        streaks = s.groupby((s != s.shift()).cumsum()).sum()
        assert int(streaks.max()) <= 3


def test_conformal_calibration_causality():
    oos_p = PROJECT_ROOT / "results" / "sirps_outputs" / "oos_predictions.parquet"
    if not oos_p.exists():
        return
    oos = pd.read_parquet(oos_p)
    sub = oos[oos["model"] == "A_RandomForest"].sort_values("date")
    first_dt = sub["date"].min()
    # Early uncalibrated dates (<20 matured priors with target_end_date < t) must remain NaN
    assert sub.loc[sub["date"] == first_dt, "q80_halfwidth"].isna().all()
    # Every calibrated interval must satisfy that >=20 priors have target_end_date < t
    cal_rows = sub.dropna(subset=["q80_halfwidth"])
    if not cal_rows.empty:
        first_cal_dt = cal_rows["date"].min()
        priors = sub[(sub["date"] < first_cal_dt) & (sub["target_end_date"] < first_cal_dt)]
        assert len(priors) >= 20
