"""SIRPS Protocol-Aligned Research Pipeline (Experiments A, A', B, C Identity Control, P, Staggered 21d Portfolio & Causal Conformal).

Aligns strictly with SIRPS_Full_Real_World_Research_Implementation_Plan.pdf:
  - Sec 10: Experiments A, A', B, C (Identity Control: A' + sector dummies + expanding purged firm mean), P (100 within-year ESG shuffles).
  - Sec 11: Baselines (Zero, ExpandingMean, MomentumRank, SimpleFactorRidge) + 2015-2018 dev grid search & freeze + model_cards.json.
  - Sec 12: Purged 63d + 5d embargo folds; quarterly refits on A'/B/C/P (>=12m train); explicit --run-holdout one-time gate for 2026.
  - Sec 14: Top-k (k=5; sensitivity k=3, 8) cohorts launched every ~21 trading days, held 63d, averaging active overlapping cohorts; 30 bps (0.3%) baseline + 0/10/30/50 bps sensitivity.
  - Sec 15: Rolling split-conformal 80% intervals calibrated STRICTLY on prior OOS errors whose target_end_date < t (no naive early fallback).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
DATA_DIR = Path(".")
if KAGGLE_INPUT_ROOT.exists():
    found = list(KAGGLE_INPUT_ROOT.rglob("model_dataset.parquet"))
    if found:
        DATA_DIR = found[0].parent
elif Path("data/kaggle_bundle/model_dataset.parquet").exists():
    DATA_DIR = Path("data/kaggle_bundle")
elif Path("data/processed/model_dataset.parquet").exists():
    DATA_DIR = Path("data/processed")

ALL_SEEDS = [42, 43, 44, 45, 46]
SEEDS = ALL_SEEDS[:int(os.getenv("SIRPS_N_SEEDS", len(ALL_SEEDS)))]
N_PERM = int(os.getenv("SIRPS_N_PERM", "100"))
EMBARGO_DAYS = 5
BASE_COST_BPS = 30.0  # Plan Sec 14 baseline: 0.3% one-way at entry and exit

NON_ESG_FEATURES = [
    "ret_5d", "ret_21d", "ret_63d", "ret_126d", "mom_12_1",
    "price_to_ma50", "price_to_ma200", "vol_63d", "beta_126d",
    "rsi_14", "vol_ratio_21_126", "max_drawdown_126d", "log_traded_value",
    "rev_growth_yoy", "net_margin", "roe", "roa", "debt_to_equity",
    "interest_coverage", "eps_growth_yoy", "ocf_to_assets", "earnings_yield",
    "book_to_price", "log_market_cap", "days_since_fin_filing",
    "nifty_ret_21d", "nifty_ret_63d", "nifty_vol_21d", "india_vix",
    "india_vix_chg_21d", "nifty_drawdown_252d", "confirmed_regime_code",
    "sector_energy_ret_21d", "sector_energy_ret_63d",
]
SIMPLE_FACTOR_FEATURES = ["mom_12_1", "book_to_price", "log_market_cap"]
ESG_INDICATORS = [
    "esg_renewable_share", "esg_energy_intensity", "esg_emissions_intensity",
    "esg_water_intensity", "esg_waste_recovery_rate", "esg_ltifr",
    "esg_women_workforce_pct", "esg_independent_directors_pct",
]
ESG_META_FEATURES = ["esg_coverage_ratio", "esg_missing_count"]

# Plan Section 11 hyperparameter search grids (tuned once on 2015-2018 dev data)
RF_GRID = [
    {"n_estimators": 300, "max_depth": d, "min_samples_leaf": lf, "max_features": 0.5}
    for d in (3, 5)
    for lf in (50, 100)
]
XGB_GRID = [
    {"n_estimators": n_est, "max_depth": d, "learning_rate": 0.03, "subsample": 0.7, "colsample_bytree": 0.7, "reg_lambda": 10.0}
    for d in (2, 3)
    for n_est in (150, 300)
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def generate_purged_annual_folds(df: pd.DataFrame, all_cal_dates: list[str], years: list[int]):
    idx_by_d = {d: i for i, d in enumerate(all_cal_dates)}
    folds = []
    for yr in years:
        test_mask = (df["date"] >= f"{yr}-01-01") & (df["date"] <= f"{yr}-12-31")
        if not test_mask.any():
            continue
        actual_start = str(df.loc[test_mask, "date"].min())
        pos = idx_by_d.get(actual_start)
        if pos is None or pos < EMBARGO_DAYS:
            continue
        embargo_cutoff = all_cal_dates[pos - EMBARGO_DAYS]
        train_mask = (df["date"] <= embargo_cutoff) & (df["target_end_date"] <= embargo_cutoff)
        if train_mask.sum() < 50:
            continue
        folds.append({
            "fold": "holdout_2026" if yr >= 2026 else f"test_{yr}",
            "year": yr,
            "is_holdout": yr >= 2026,
            "embargo_cutoff": embargo_cutoff,
            "test_start": actual_start,
            "train_idx": df.index[train_mask].to_numpy(),
            "test_idx": df.index[test_mask].to_numpy(),
        })
    return folds


def generate_quarterly_folds(df: pd.DataFrame, all_cal_dates: list[str], include_holdout: bool = False):
    """Plan Sec 12: Quarterly test blocks starting after >=12m training from first ESG availability."""
    idx_by_d = {d: i for i, d in enumerate(all_cal_dates)}
    q_labels = pd.PeriodIndex(df["date"], freq="Q").astype(str)
    first_dt = pd.Timestamp(str(df["date"].min()))
    min_test_dt = (first_dt + pd.DateOffset(months=12)).strftime("%Y-%m-%d")

    folds = []
    for q in sorted(q_labels.unique()):
        is_ho = q.startswith("2026")
        if is_ho and not include_holdout:
            continue
        test_mask = q_labels == q
        actual_start = str(df.loc[test_mask, "date"].min())
        if actual_start < min_test_dt:
            continue
        pos = idx_by_d.get(actual_start)
        if pos is None or pos < EMBARGO_DAYS:
            continue
        embargo_cutoff = all_cal_dates[pos - EMBARGO_DAYS]
        train_mask = (df["date"] <= embargo_cutoff) & (df["target_end_date"] <= embargo_cutoff)
        if train_mask.sum() < 30:
            continue
        folds.append({
            "fold": f"{'holdout_' if is_ho else 'q_'}{q}",
            "quarter": q,
            "is_holdout": is_ho,
            "embargo_cutoff": embargo_cutoff,
            "test_start": actual_start,
            "train_idx": df.index[train_mask].to_numpy(),
            "test_idx": df.index[test_mask].to_numpy(),
        })
    return folds


def fit_transform_split(X_tr: pd.DataFrame, X_te: pd.DataFrame, scale: bool = True, esg_cols_check: list[str] | None = None):
    tr = X_tr.copy()
    te = X_te.copy()
    valid_cols = []
    for c in tr.columns:
        cov = tr[c].notna().mean()
        if esg_cols_check and c in esg_cols_check:
            if cov >= 0.70 and tr[c].notna().sum() >= 5:
                valid_cols.append(c)
        elif tr[c].notna().sum() >= 5:
            valid_cols.append(c)

    tr = tr[valid_cols]
    te = te[valid_cols]
    miss_cols = [c for c in valid_cols if tr[c].isna().any() or te[c].isna().any()]
    tr_miss = pd.DataFrame({f"{c}__miss": tr[c].isna().astype(float) for c in miss_cols}, index=tr.index)
    te_miss = pd.DataFrame({f"{c}__miss": te[c].isna().astype(float) for c in miss_cols}, index=te.index)

    for c in valid_cols:
        lo, hi = tr[c].quantile([0.01, 0.99])
        tr[c] = tr[c].clip(lo, hi)
        te[c] = te[c].clip(lo, hi)
        med = tr[c].median()
        tr[c] = tr[c].fillna(med)
        te[c] = te[c].fillna(med)
        if scale:
            mu = tr[c].mean()
            sd = tr[c].std(ddof=0)
            if sd > 1e-12:
                tr[c] = (tr[c] - mu) / sd
                te[c] = (te[c] - mu) / sd
            else:
                tr[c] = 0.0
                te[c] = 0.0

    X_tr_arr = np.hstack([tr.values, tr_miss.values]) if miss_cols else tr.values
    X_te_arr = np.hstack([te.values, te_miss.values]) if miss_cols else te.values
    out_cols = valid_cols + [f"{c}__miss" for c in miss_cols]
    return X_tr_arr, X_te_arr, out_cols


def compute_rank_ic(df_eval: pd.DataFrame, pred_col: str = "yhat") -> float:
    ics = []
    for _, grp in df_eval.groupby("date"):
        if len(grp) < 5 or grp[pred_col].nunique() < 2 or grp["y_excess"].nunique() < 2:
            continue
        r, _ = spearmanr(grp[pred_col], grp["y_excess"])
        if pd.notna(r):
            ics.append(float(r))
    return float(np.mean(ics)) if ics else float("nan")


def score_predictions(y_true: np.ndarray, yhat: np.ndarray, dates: pd.Series) -> dict:
    err = yhat - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.mean(y_true ** 2))
    oos_r2 = 1.0 - float(np.mean(err ** 2)) / denom if denom > 1e-12 else float("nan")
    dir_acc = float(np.mean((yhat > 0) == (y_true > 0)))
    rank_ic = compute_rank_ic(pd.DataFrame({"date": dates.values, "y_excess": y_true, "yhat": yhat}))
    return {"rmse": rmse, "mae": mae, "oos_r2": oos_r2, "dir_acc": dir_acc, "rank_ic": rank_ic}


def train_and_predict_family(family: str, X_tr: np.ndarray, y_tr_wins: np.ndarray, X_te: np.ndarray, params: dict | None = None, seed: int = 42):
    if family == "Ridge":
        alphas = np.logspace(-2, 4, 25)
        m = RidgeCV(alphas=alphas).fit(X_tr, y_tr_wins)
        return m.predict(X_te), None
    elif family == "RandomForest":
        p = params or RF_GRID[0]
        m = RandomForestRegressor(**p, random_state=seed, n_jobs=-1).fit(X_tr, y_tr_wins)
        return m.predict(X_te), m.feature_importances_
    elif family == "XGBoost":
        if not HAS_XGB:
            raise RuntimeError("xgboost not installed")
        p = params or XGB_GRID[0]
        m = XGBRegressor(**p, random_state=seed, n_jobs=-1, tree_method="hist", verbosity=0).fit(X_tr, y_tr_wins)
        return m.predict(X_te), m.feature_importances_
    raise ValueError(f"Unknown family: {family}")


def tune_and_freeze_2015_2018(df: pd.DataFrame, all_cal_dates: list[str], non_esg_cols: list[str]) -> dict:
    """Plan Sec 11: Tune RF & XGB grids once on 2015-2018 inner purged dev folds and freeze."""
    dev_folds = generate_purged_annual_folds(df, all_cal_dates, [2017, 2018])
    frozen = {"RandomForest": RF_GRID[0], "XGBoost": XGB_GRID[0] if HAS_XGB else None}
    tuning_logs = []

    if not dev_folds:
        return {"frozen": frozen, "dev_logs": tuning_logs}

    for fam, grid in [("RandomForest", RF_GRID)] + ([("XGBoost", XGB_GRID)] if HAS_XGB else []):
        best_msfe = float("inf")
        best_p = grid[0]
        for cand in grid:
            msfes = []
            for f in dev_folds:
                tr, te = df.loc[f["train_idx"]], df.loc[f["test_idx"]]
                y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
                y_tr = tr["y_excess"].clip(y_lo, y_hi).values
                X_tr_m, X_te_m, _ = fit_transform_split(tr[non_esg_cols], te[non_esg_cols], scale=False)
                yhat, _ = train_and_predict_family(fam, X_tr_m, y_tr, X_te_m, params=cand, seed=42)
                msfes.append(float(np.mean((yhat - te["y_excess"].values) ** 2)))
            mean_msfe = float(np.mean(msfes))
            tuning_logs.append({"family": fam, "params": cand, "dev_msfe": mean_msfe})
            if mean_msfe < best_msfe:
                best_msfe = mean_msfe
                best_p = cand
        frozen[fam] = best_p
    return {"frozen": frozen, "dev_logs": tuning_logs}


def add_identity_control_columns(tr_df: pd.DataFrame, te_df: pd.DataFrame, sector_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Plan Sec 10 Experiment C: expanding, purged per-firm mean excess return + sector dummies."""
    g_mean = float(tr_df["y_excess"].mean())
    firm_means = tr_df.groupby("company_id")["y_excess"].mean().to_dict()
    tr_out = tr_df[sector_cols].copy()
    te_out = te_df[sector_cols].copy()
    tr_out["firm_purged_mean_y"] = tr_df["company_id"].map(firm_means).fillna(g_mean)
    te_out["firm_purged_mean_y"] = te_df["company_id"].map(firm_means).fillna(g_mean)
    return tr_out, te_out, sector_cols + ["firm_purged_mean_y"]


def apply_causal_conformal_80(oos_all: pd.DataFrame) -> pd.DataFrame:
    """Plan Sec 15: Calibrate 80% residuals ONLY from forecasts whose target_end_date < t (no naive early fallback)."""
    out = oos_all.sort_values(["model", "date", "company_id"]).reset_index(drop=True).copy()
    out["abs_err"] = (out["y_excess"] - out["yhat"]).abs()
    q80_vals = np.full(len(out), np.nan, dtype=float)

    for _, grp_idx in out.groupby("model", sort=False).groups.items():
        sub = out.loc[list(grp_idx)].sort_values("date")
        # Iterate unique dates in chronological order; residuals enter ONLY when target_end_date < current_t
        dates_u = sub["date"].unique()
        tend_arr = sub["target_end_date"].astype(str).values
        err_arr = sub["abs_err"].values
        date_arr = sub["date"].astype(str).values
        idx_arr = sub.index.to_numpy()
        for dt in dates_u:
            calib_mask = (date_arr < dt) & (tend_arr < dt) & np.isfinite(err_arr)
            cur_mask = date_arr == dt
            if calib_mask.sum() >= 20:
                q_hw = float(np.quantile(err_arr[calib_mask], 0.80))
                q80_vals[idx_arr[cur_mask]] = q_hw

    out["q80_halfwidth"] = q80_vals
    out["pred_p10"] = out["yhat"] - out["q80_halfwidth"]
    out["pred_p90"] = out["yhat"] + out["q80_halfwidth"]
    return out


def run_staggered_portfolio_backtest(
    preds_df: pd.DataFrame,
    mkt_df: pd.DataFrame,
    model_tag: str,
    top_k: int = 5,
    cost_bps: float = BASE_COST_BPS,
    step_every: int = 4,  # ~20 trading days (4 x 5d rebalance steps) approximating Sec 14's 21-day schedule
) -> tuple[dict, pd.DataFrame]:
    """Plan Sec 14: Equal-weight Top-K cohorts initiated every ~21d, held 63d, averaging active cohorts."""
    sub = preds_df[preds_df["model"] == model_tag].sort_values(["date", "company_id"]).copy()
    if sub.empty:
        return {}, pd.DataFrame()

    rf_map = mkt_df.set_index("date")["rbi_91d_tbill_pct"].to_dict()
    tc = 2.0 * (float(cost_bps) / 10000.0)  # entry + exit one-way cost

    # 1. Build 63d cohort track on staggered 21-day launch schedule
    dates_u = sorted(sub["date"].unique().tolist())
    launch_dates = dates_u[::step_every]
    cohorts = []
    for pos, dt in enumerate(launch_dates):
        grp = sub[sub["date"] == dt]
        if len(grp) < max(3, min(top_k, len(grp))):
            continue
        k_eff = min(top_k, len(grp))
        top = grp.nlargest(k_eff, "yhat")
        bot = grp.nsmallest(k_eff, "yhat")
        top_gross = float(np.mean(np.expm1(top["y_abs"].values)))
        bot_gross = float(np.mean(np.expm1(bot["y_abs"].values)))
        ew_gross = float(np.mean(np.expm1(grp["y_abs"].values)))
        tri_ret = float(np.expm1(grp["tri_log_ret_63d"].iloc[0]))
        rf_63d = (float(rf_map.get(dt, 6.5)) / 100.0) * (63.0 / 252.0)
        cohorts.append({
            "launch_pos": pos,
            "date": dt,
            "regime": grp["regime"].iloc[0],
            "k_eff": k_eff,
            "top_gross_63d": top_gross,
            "top_net_63d": top_gross - tc,
            "ew_net_63d": ew_gross - tc,
            "tri_63d": tri_ret,
            "long_short_spread_63d": top_gross - bot_gross,
            "rf_63d": rf_63d,
            "cost_drag_63d": tc,
        })

    if not cohorts:
        return {}, pd.DataFrame()
    cdf = pd.DataFrame(cohorts)

    # 2. Aggregate staggered 21-day cohorts into active-window averaged ~21-day step returns
    # Each 63d cohort spans ~3 staggered 21-day launches (t, t+1, t+2 in launch steps), earning ~1/3 cumulative return per 21d step
    step_rows = []
    for i in range(len(cdf)):
        active = cdf.iloc[max(0, i - 2): i + 1]
        r_top_net = float(np.mean([(1.0 + x) ** (1.0 / 3.0) - 1.0 for x in active["top_net_63d"]]))
        r_top_gross = float(np.mean([(1.0 + x) ** (1.0 / 3.0) - 1.0 for x in active["top_gross_63d"]]))
        r_ew_net = float(np.mean([(1.0 + x) ** (1.0 / 3.0) - 1.0 for x in active["ew_net_63d"]]))
        r_tri = float(np.mean([(1.0 + x) ** (1.0 / 3.0) - 1.0 for x in active["tri_63d"]]))
        rf_21d = float(active["rf_63d"].mean() / 3.0)
        step_rows.append({
            "date": cdf["date"].iloc[i],
            "regime": cdf["regime"].iloc[i],
            "active_cohorts": int(len(active)),
            "top_net_step": r_top_net,
            "top_gross_step": r_top_gross,
            "ew_net_step": r_ew_net,
            "tri_step": r_tri,
            "rf_step": rf_21d,
            "long_short_spread_63d": float(cdf["long_short_spread_63d"].iloc[i]),
        })

    sdf = pd.DataFrame(step_rows)
    for col, nav_col in [("top_net_step", "nav_top_net"), ("top_gross_step", "nav_top_gross"), ("ew_net_step", "nav_ew"), ("tri_step", "nav_tri")]:
        sdf[nav_col] = (1.0 + sdf[col]).cumprod()

    # Check zero-cost equality invariant cleanly
    if float(cost_bps) == 0.0:
        assert np.allclose(sdf["top_net_step"], sdf["top_gross_step"], atol=1e-12)

    n_steps = len(sdf)  # 12 steps ~ 1 trading year (252 / 21)
    ann_scale = 12.0
    ex = sdf["top_net_step"] - sdf["rf_step"]
    cagr_net = float(sdf["nav_top_net"].iloc[-1] ** (ann_scale / n_steps) - 1.0) if (n_steps > 0 and sdf["nav_top_net"].iloc[-1] > 0) else np.nan
    cagr_tri = float(sdf["nav_tri"].iloc[-1] ** (ann_scale / n_steps) - 1.0) if (n_steps > 0 and sdf["nav_tri"].iloc[-1] > 0) else np.nan
    cagr_ew = float(sdf["nav_ew"].iloc[-1] ** (ann_scale / n_steps) - 1.0) if (n_steps > 0 and sdf["nav_ew"].iloc[-1] > 0) else np.nan
    ann_vol = float(sdf["top_net_step"].std(ddof=1) * np.sqrt(ann_scale)) if n_steps > 1 else np.nan
    sharpe = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(ann_scale)) if (n_steps > 1 and ex.std(ddof=1) > 1e-12) else np.nan
    dd_std = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)))
    sortino = float((ex.mean() / dd_std) * np.sqrt(ann_scale)) if dd_std > 1e-12 else np.nan
    roll_max = sdf["nav_top_net"].cummax()
    max_dd = float(((sdf["nav_top_net"] / roll_max) - 1.0).min())

    summary = {
        "model": model_tag,
        "top_k": int(top_k),
        "cost_bps_one_way": float(cost_bps),
        "staggered_21d_cohorts": int(n_steps),
        "cagr_top_net": cagr_net,
        "cagr_ew_net": cagr_ew,
        "cagr_nifty_tri": cagr_tri,
        "ann_vol": ann_vol,
        "sharpe_net": sharpe,
        "sortino_net": sortino,
        "max_drawdown": max_dd,
        "mean_63d_top_net": float(cdf["top_net_63d"].mean()),
        "mean_63d_tri": float(cdf["tri_63d"].mean()),
        "mean_63d_long_short_spread": float(cdf["long_short_spread_63d"].mean()),
    }
    return summary, sdf


def main():
    parser = argparse.ArgumentParser(description="SIRPS Protocol-Compliant Research Pipeline")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--out-dir", default=os.getenv("SIRPS_OUT_DIR", "./sirps_outputs"))
    parser.add_argument("--run-holdout", action="store_true", default=(os.getenv("SIRPS_RUN_HOLDOUT", "0") == "1"),
                        help="Explicitly unlock one-time evaluation of >=2026 holdout (Plan Sec 12)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_dir / "model_dataset.parquet")
    mkt = pd.read_parquet(data_dir / "market_daily.parquet")
    cm = pd.read_parquet(data_dir / "company_master.parquet")
    all_cal_dates = sorted(mkt["date"].unique().tolist())

    # Attach sector one-hot dummies for Experiment C Identity Control (Plan Sec 10)
    sec_dummies = pd.get_dummies(cm.set_index("company_id")["sector"].fillna("Other"), prefix="sec").astype(float)
    sector_cols = list(sec_dummies.columns)
    df = df.merge(sec_dummies, on="company_id", how="left")

    print(f"Loaded bundle from {data_dir.resolve()} -> {df.shape} | Companies: {df['company_id'].nunique()} | Run Holdout={args.run_holdout}")

    non_esg_cols = [c for c in NON_ESG_FEATURES if c in df.columns]
    esg_cols_all = non_esg_cols + [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df.columns]
    families = ["Ridge", "RandomForest"] + (["XGBoost"] if HAS_XGB else [])

    # 1. Tune & freeze RF / XGBoost once on 2015-2018 dev folds
    tune_res = tune_and_freeze_2015_2018(df, all_cal_dates, non_esg_cols)
    frozen_params = tune_res["frozen"]
    print("Frozen 2015-2018 dev hyperparameters:", frozen_params)

    # Save reproducible Model Cards
    model_cards = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "data_cutoff": str(df["date"].max()),
        "run_holdout_unlocked": bool(args.run_holdout),
        "n_rows": int(len(df)),
        "n_companies": int(df["company_id"].nunique()),
        "seeds": SEEDS,
        "non_esg_features": non_esg_cols,
        "esg_features": [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df.columns],
        "frozen_hyperparameters": frozen_params,
        "dev_tuning_2015_2018": tune_res["dev_logs"],
    }
    (out_dir / "model_cards.json").write_text(json.dumps(model_cards, indent=2), encoding="utf-8")

    # 2. EXPERIMENT A (Full Non-ESG 2019-2025 + optional 2026 Holdout)
    exp_years = list(range(2019, 2027 if args.run_holdout else 2026))
    folds_a = generate_purged_annual_folds(df, all_cal_dates, exp_years)
    exp_a_rows, oos_preds_list = [], []

    for f in folds_a:
        tr, te = df.loc[f["train_idx"]], df.loc[f["test_idx"]]
        y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
        y_tr_wins = tr["y_excess"].clip(y_lo, y_hi).values
        y_te_raw = te["y_excess"].values

        # Constant + MomentumRank + SimpleFactorRidge baselines
        tr_mom_std = float(tr["mom_12_1"].std(ddof=0)) or 1.0
        y_tr_std = float(tr["y_excess"].std(ddof=0)) or 0.1
        yhat_mom = ((te["mom_12_1"].fillna(tr["mom_12_1"].median()) - tr["mom_12_1"].mean()) / tr_mom_std) * (0.05 * y_tr_std)
        for bname, yhat in [
            ("Zero", np.zeros(len(te))),
            ("ExpandingMean", np.full(len(te), float(tr["y_excess"].mean()))),
            ("MomentumRank", yhat_mom.values),
        ]:
            exp_a_rows.append({"experiment": "A", "fold": f["fold"], "is_holdout": f["is_holdout"], "model": bname, "seed": 0, "train_n": len(tr), "test_n": len(te), **score_predictions(y_te_raw, yhat, te["date"])})

        Xs_tr, Xs_te, _ = fit_transform_split(tr[SIMPLE_FACTOR_FEATURES], te[SIMPLE_FACTOR_FEATURES], scale=True)
        yhat_sf, _ = train_and_predict_family("Ridge", Xs_tr, y_tr_wins, Xs_te)
        exp_a_rows.append({"experiment": "A", "fold": f["fold"], "is_holdout": f["is_holdout"], "model": "SimpleFactorRidge", "seed": 0, "train_n": len(tr), "test_n": len(te), **score_predictions(y_te_raw, yhat_sf, te["date"])})

        for fam in families:
            seed_list = [42] if fam == "Ridge" else SEEDS
            X_tr_m, X_te_m, _ = fit_transform_split(tr[non_esg_cols], te[non_esg_cols], scale=(fam == "Ridge"))
            seed_preds = []
            for sd in seed_list:
                yhat, _ = train_and_predict_family(fam, X_tr_m, y_tr_wins, X_te_m, params=frozen_params.get(fam), seed=sd)
                seed_preds.append(yhat)
                exp_a_rows.append({"experiment": "A", "fold": f["fold"], "is_holdout": f["is_holdout"], "model": f"A_{fam}", "seed": sd, "train_n": len(tr), "test_n": len(te), **score_predictions(y_te_raw, yhat, te["date"])})
            p_df = te[["company_id", "date", "entry_date", "target_end_date", "regime", "has_esg", "y_excess", "y_abs", "tri_log_ret_63d"]].copy()
            p_df["model"], p_df["fold"], p_df["is_holdout"], p_df["yhat"] = f"A_{fam}", f["fold"], f["is_holdout"], np.mean(seed_preds, axis=0)
            oos_preds_list.append(p_df)

    df_exp_a = pd.DataFrame(exp_a_rows)
    df_exp_a.to_csv(out_dir / "exp_a_metrics.csv", index=False)

    # 3. EXPERIMENTS A' vs B vs C (Identity Control) on Quarterly ESG Refits
    df_esg = df[df["has_esg"] == True].copy().reset_index(drop=True)
    folds_ab = generate_quarterly_folds(df_esg, all_cal_dates, include_holdout=args.run_holdout)
    exp_ab_rows, fi_rows = [], []
    esg_check_set = [c for c in ESG_INDICATORS if c in df_esg.columns]

    for f in folds_ab:
        tr, te = df_esg.loc[f["train_idx"]], df_esg.loc[f["test_idx"]]
        y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
        y_tr_wins = tr["y_excess"].clip(y_lo, y_hi).values
        y_te_raw = te["y_excess"].values
        tr_c_extra, te_c_extra, c_extra_cols = add_identity_control_columns(tr, te, sector_cols)

        configs = [
            ("A_prime", tr[non_esg_cols], te[non_esg_cols], None),
            ("B", tr[esg_cols_all], te[esg_cols_all], esg_check_set),
            ("C", pd.concat([tr[non_esg_cols], tr_c_extra], axis=1), pd.concat([te[non_esg_cols], te_c_extra], axis=1), None),
        ]
        for tag, raw_tr, raw_te, esg_chk in configs:
            for fam in families:
                seed_list = [42] if fam == "Ridge" else SEEDS
                X_tr_m, X_te_m, used_cols = fit_transform_split(raw_tr, raw_te, scale=(fam == "Ridge"), esg_cols_check=esg_chk)
                seed_preds = []
                for sd in seed_list:
                    yhat, fi = train_and_predict_family(fam, X_tr_m, y_tr_wins, X_te_m, params=frozen_params.get(fam), seed=sd)
                    seed_preds.append(yhat)
                    exp_ab_rows.append({"experiment": tag, "fold": f["fold"], "is_holdout": f["is_holdout"], "model": f"{tag}_{fam}", "family": fam, "seed": sd, "train_n": len(tr), "test_n": len(te), "n_features": len(used_cols), **score_predictions(y_te_raw, yhat, te["date"])})
                    if fi is not None and not f["is_holdout"] and sd == 42 and tag == "B":
                        for cn, imp in zip(used_cols, fi):
                            fi_rows.append({"fold": f["fold"], "family": fam, "feature": cn, "importance": float(imp)})
                p_df = te[["company_id", "date", "entry_date", "target_end_date", "regime", "has_esg", "y_excess", "y_abs", "tri_log_ret_63d"]].copy()
                p_df["model"], p_df["fold"], p_df["is_holdout"], p_df["yhat"] = f"{tag}_{fam}", f["fold"], f["is_holdout"], np.mean(seed_preds, axis=0)
                oos_preds_list.append(p_df)

    df_exp_ab = pd.DataFrame(exp_ab_rows)
    df_exp_ab.to_csv(out_dir / "exp_ab_comparison.csv", index=False)
    if fi_rows:
        pd.DataFrame(fi_rows).groupby(["family", "feature"])["importance"].mean().reset_index().sort_values(["family", "importance"], ascending=[True, False]).to_csv(out_dir / "feature_importance.csv", index=False)

    # 4. EXPERIMENT P (100 Within-Year ESG Shuffles for RF & XGB if present)
    non_ho_ab = [f for f in folds_ab if not f["is_holdout"]]
    df_esg_yr = df_esg.copy()
    df_esg_yr["yr"] = df_esg_yr["date"].str[:4]
    esg_shuffle_cols = [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df_esg_yr.columns]

    for fam in (["RandomForest"] + (["XGBoost"] if HAS_XGB else [])):
        if not non_ho_ab:
            continue
        rng = np.random.default_rng(12345)
        real_b = df_exp_ab[(~df_exp_ab["is_holdout"]) & (df_exp_ab["model"] == f"B_{fam}")]
        real_rmse, real_ic = float(real_b["rmse"].mean()), float(real_b["rank_ic"].mean())
        p_rows = []
        for p_idx in range(N_PERM):
            perm_df = df_esg_yr.copy()
            for _, idx_grp in perm_df.groupby("yr").groups.items():
                pos_idx = list(idx_grp)
                perm_df.loc[pos_idx, esg_shuffle_cols] = perm_df.loc[rng.permutation(pos_idx), esg_shuffle_cols].values
            f_rmses, f_ics = [], []
            for f in non_ho_ab:
                tr, te = perm_df.loc[f["train_idx"]], perm_df.loc[f["test_idx"]]
                y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
                y_tr = tr["y_excess"].clip(y_lo, y_hi).values
                X_tr_m, X_te_m, _ = fit_transform_split(tr[esg_cols_all], te[esg_cols_all], scale=False, esg_cols_check=esg_check_set)
                yhat, _ = train_and_predict_family(fam, X_tr_m, y_tr, X_te_m, params=frozen_params.get(fam), seed=42)
                sc = score_predictions(te["y_excess"].values, yhat, te["date"])
                f_rmses.append(sc["rmse"])
                if pd.notna(sc["rank_ic"]):
                    f_ics.append(sc["rank_ic"])
            p_rows.append({
                "perm_id": p_idx + 1, "family": fam,
                "placebo_rmse": float(np.mean(f_rmses)),
                "placebo_rank_ic": float(np.mean(f_ics)) if f_ics else np.nan,
                "real_b_rmse": real_rmse, "real_b_rank_ic": real_ic,
            })
        fname = "exp_p_placebo_rf.csv" if fam == "RandomForest" else "exp_p_placebo.csv"
        pd.DataFrame(p_rows).to_csv(out_dir / fname, index=False)

    # 5. CAUSAL CONFORMAL 80%, REGIME STRATIFICATION, HOLDOUT & STAGGERED 21-DAY PORTFOLIO BACKTEST
    oos_raw = pd.concat(oos_preds_list, ignore_index=True) if oos_preds_list else pd.DataFrame()
    if not oos_raw.empty:
        oos_all = apply_causal_conformal_80(oos_raw)
        oos_all.to_parquet(out_dir / "oos_predictions.parquet", index=False)

        # Conformal coverage report by model, fold, and regime (Sec 15)
        oos_cal = oos_all.dropna(subset=["q80_halfwidth"]).copy()
        oos_cal["covered"] = (oos_cal["y_excess"] >= oos_cal["pred_p10"]) & (oos_cal["y_excess"] <= oos_cal["pred_p90"])
        cov_rows = []
        for (mod, reg), grp in oos_cal.groupby(["model", "regime"]):
            cov_rows.append({"level": "regime", "model": mod, "group": reg, "n_calibrated": len(grp), "empirical_coverage": float(grp["covered"].mean()), "mean_halfwidth": float(grp["q80_halfwidth"].mean())})
        for (mod, fld), grp in oos_cal.groupby(["model", "fold"]):
            cov_rows.append({"level": "fold", "model": mod, "group": fld, "n_calibrated": len(grp), "empirical_coverage": float(grp["covered"].mean()), "mean_halfwidth": float(grp["q80_halfwidth"].mean())})
        pd.DataFrame(cov_rows).to_csv(out_dir / "conformal_coverage_report.csv", index=False)

        # Regime-stratified evaluation (separate from Identity Control Experiment C)
        reg_rows = []
        for (mod, reg), grp in oos_all[~oos_all["is_holdout"]].groupby(["model", "regime"]):
            reg_rows.append({"model": mod, "regime": reg, "n_obs": len(grp), **score_predictions(grp["y_excess"].values, grp["yhat"].values, grp["date"])})
        pd.DataFrame(reg_rows).to_csv(out_dir / "regime_stratified_metrics.csv", index=False)
        # Keep compatibility CSV name alongside properly labeled file
        pd.DataFrame(reg_rows).to_csv(out_dir / "exp_c_regime_metrics.csv", index=False)

        if args.run_holdout and oos_all["is_holdout"].any():
            ho_rows = []
            for mod, grp in oos_all[oos_all["is_holdout"]].groupby("model"):
                ho_rows.append({"model": mod, "n_obs": len(grp), **score_predictions(grp["y_excess"].values, grp["yhat"].values, grp["date"])})
            pd.DataFrame(ho_rows).to_csv(out_dir / "holdout_2026_metrics.csv", index=False)

        # Staggered 21-day cohort backtest (k=5, 30 bps baseline) + k/cost sensitivity
        bt_summaries, bt_curves, sens_rows = [], [], []
        for mod in sorted(oos_all["model"].unique()):
            bs, cdf = run_staggered_portfolio_backtest(oos_all[~oos_all["is_holdout"]], mkt, mod, top_k=5, cost_bps=BASE_COST_BPS)
            if bs:
                bt_summaries.append(bs)
                cdf["model"] = mod
                bt_curves.append(cdf)
            if mod in ("A_XGBoost", "A_RandomForest", "B_RandomForest", "C_RandomForest"):
                for k_s in (3, 5, 8):
                    for bps_s in (0.0, 10.0, 30.0, 50.0):
                        s_bs, _ = run_staggered_portfolio_backtest(oos_all[~oos_all["is_holdout"]], mkt, mod, top_k=k_s, cost_bps=bps_s)
                        if s_bs:
                            sens_rows.append(s_bs)
        if bt_summaries:
            pd.DataFrame(bt_summaries).to_csv(out_dir / "backtest_summary.csv", index=False)
            pd.concat(bt_curves, ignore_index=True).to_csv(out_dir / "backtest_equity_curve.csv", index=False)
        if sens_rows:
            pd.DataFrame(sens_rows).to_csv(out_dir / "portfolio_sensitivity.csv", index=False)

    print(f"Protocol-compliant outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
