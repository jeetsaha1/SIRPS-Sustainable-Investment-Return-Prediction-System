"""SIRPS Full Real-World Research Pipeline for Kaggle (Experiments A, A', B, C, P, Portfolio & 2026 Holdout).

Run on Kaggle with the `data/kaggle_bundle/` dataset attached.
Produces all experiment tables, placebo tests, portfolio backtests, and serving files in `./sirps_outputs/`.
"""

from __future__ import annotations

import json
import os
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

# Paths (auto-detect Kaggle vs local dry-run)
KAGGLE_INPUT_ROOT = Path("/kaggle/input")
DATA_DIR = Path(".")
if KAGGLE_INPUT_ROOT.exists():
    # Find directory containing model_dataset.parquet
    found = list(KAGGLE_INPUT_ROOT.rglob("model_dataset.parquet"))
    if found:
        DATA_DIR = found[0].parent
elif Path("data/kaggle_bundle/model_dataset.parquet").exists():
    DATA_DIR = Path("data/kaggle_bundle")

OUT_DIR = Path(os.getenv("SIRPS_OUT_DIR", "./sirps_outputs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_SEEDS = [42, 43, 44, 45, 46]
SEEDS = ALL_SEEDS[:int(os.getenv("SIRPS_N_SEEDS", len(ALL_SEEDS)))]
N_PERM = int(os.getenv("SIRPS_N_PERM", "100"))
EMBARGO_DAYS = 5
TX_COST_BPS = 20.0  # 20 bps per side -> 40 bps round trip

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


def build_trading_shift_map(dates: list[str]) -> dict[str, int]:
    u = sorted(set(dates))
    return {d: i for i, d in enumerate(u)}


def generate_purged_folds(df: pd.DataFrame, all_cal_dates: list[str], years: list[int], include_holdout: bool = False):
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
        train_mask = (df["date"] < embargo_cutoff) & (df["target_end_date"] < actual_start)
        if train_mask.sum() < 30:
            continue
        folds.append({
            "fold": f"test_{yr}",
            "test_start": actual_start,
            "test_end": str(df.loc[test_mask, "date"].max()),
            "embargo_cutoff": embargo_cutoff,
            "train_idx": df.index[train_mask].tolist(),
            "test_idx": df.index[test_mask].tolist(),
            "is_holdout": False,
        })

    if include_holdout:
        test_mask = df["date"] >= "2026-01-01"
        if test_mask.any():
            actual_start = str(df.loc[test_mask, "date"].min())
            pos = idx_by_d.get(actual_start)
            if pos is not None and pos >= EMBARGO_DAYS:
                embargo_cutoff = all_cal_dates[pos - EMBARGO_DAYS]
                train_mask = (df["date"] < embargo_cutoff) & (df["target_end_date"] < actual_start)
                if train_mask.sum() >= 30:
                    folds.append({
                        "fold": "holdout_2026",
                        "test_start": actual_start,
                        "test_end": str(df.loc[test_mask, "date"].max()),
                        "embargo_cutoff": embargo_cutoff,
                        "train_idx": df.index[train_mask].tolist(),
                        "test_idx": df.index[test_mask].tolist(),
                        "is_holdout": True,
                    })
    return folds


def fit_transform_split(X_tr: pd.DataFrame, X_te: pd.DataFrame, scale: bool = True, esg_cols_check: list[str] | None = None):
    """Fit winsorization (1%/99%), median imputation, missing indicators, and optional scaling strictly on X_tr."""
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
    """Mean cross-sectional Spearman rank correlation across rebalance dates with >= 5 stocks."""
    ics = []
    for _, grp in df_eval.groupby("date"):
        if len(grp) < 5:
            continue
        if grp[pred_col].nunique() < 2 or grp["y_excess"].nunique() < 2:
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


def train_and_predict_family(family: str, X_tr: np.ndarray, y_tr_wins: np.ndarray, X_te: np.ndarray, seed: int = 42):
    if family == "Ridge":
        alphas = np.logspace(-2, 4, 25)
        m = RidgeCV(alphas=alphas).fit(X_tr, y_tr_wins)
        return m.predict(X_te), None
    elif family == "RandomForest":
        m = RandomForestRegressor(
            n_estimators=300, max_depth=6, min_samples_leaf=15,
            max_features="sqrt", random_state=seed, n_jobs=-1
        ).fit(X_tr, y_tr_wins)
        return m.predict(X_te), m.feature_importances_
    elif family == "XGBoost":
        if not HAS_XGB:
            raise RuntimeError("xgboost not installed")
        m = XGBRegressor(
            n_estimators=350, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=15,
            random_state=seed, n_jobs=-1, tree_method="hist", verbosity=0
        ).fit(X_tr, y_tr_wins)
        return m.predict(X_te), m.feature_importances_
    raise ValueError(f"Unknown model family: {family}")


def run_portfolio_backtest(preds_df: pd.DataFrame, mkt_df: pd.DataFrame, model_tag: str) -> tuple[dict, pd.DataFrame]:
    """Cost-aware overlapping 63d cohort top-quartile long portfolio vs equal-weight universe & NIFTY TRI."""
    sub = preds_df[preds_df["model"] == model_tag].sort_values(["date", "company_id"]).copy()
    if sub.empty:
        return {}, pd.DataFrame()

    rf_map = mkt_df.set_index("date")["rbi_91d_tbill_pct"].to_dict()
    tc = 2.0 * (TX_COST_BPS / 10000.0)

    cohort_rows = []
    for dt, grp in sub.groupby("date"):
        if len(grp) < 4:
            continue
        k = max(1, len(grp) // 4)
        top = grp.nlargest(k, "yhat")
        bot = grp.nsmallest(k, "yhat")
        # Arithmetic simple 63d returns from log returns
        ew_ret = float(np.mean(np.expm1(grp["y_abs"].values)))
        top_gross = float(np.mean(np.expm1(top["y_abs"].values)))
        bot_gross = float(np.mean(np.expm1(bot["y_abs"].values)))
        tri_ret = float(np.expm1(grp["tri_log_ret_63d"].iloc[0])) if "tri_log_ret_63d" in grp.columns else float(np.mean(np.expm1(grp["y_abs"].values - grp["y_excess"].values)))
        top_net = top_gross - tc
        rf_63d = (float(rf_map.get(dt, 6.5)) / 100.0) * (63.0 / 252.0)
        cohort_rows.append({
            "date": dt,
            "regime": grp["regime"].iloc[0],
            "n_stocks": len(grp),
            "top_k": k,
            "top_gross_63d": top_gross,
            "top_net_63d": top_net,
            "bot_gross_63d": bot_gross,
            "ew_universe_63d": ew_ret,
            "nifty_tri_63d": tri_ret,
            "excess_top_net_vs_tri": top_net - tri_ret,
            "long_short_spread_63d": top_gross - bot_gross,
            "rf_63d": rf_63d,
        })

    cdf = pd.DataFrame(cohort_rows)
    if cdf.empty:
        return {}, cdf

    # Non-overlapping quarterly proxy (every ~13th 5-day cohort = ~65 trading days)
    q_cdf = cdf.iloc[::13].copy().reset_index(drop=True)
    for col, nav_col in [("top_net_63d", "nav_top_net"), ("ew_universe_63d", "nav_ew"), ("nifty_tri_63d", "nav_tri")]:
        q_cdf[nav_col] = (1.0 + q_cdf[col]).cumprod()

    ex_net = q_cdf["top_net_63d"] - q_cdf["rf_63d"]
    ann_ret = float((q_cdf["nav_top_net"].iloc[-1]) ** (4.0 / len(q_cdf)) - 1.0) if (len(q_cdf) > 0 and q_cdf["nav_top_net"].iloc[-1] > 0) else np.nan
    ann_tri = float((q_cdf["nav_tri"].iloc[-1]) ** (4.0 / len(q_cdf)) - 1.0) if (len(q_cdf) > 0 and q_cdf["nav_tri"].iloc[-1] > 0) else np.nan
    ann_vol = float(q_cdf["top_net_63d"].std(ddof=1) * np.sqrt(4.0)) if len(q_cdf) > 1 else np.nan
    sharpe = float((ex_net.mean() / ex_net.std(ddof=1)) * np.sqrt(4.0)) if ex_net.std(ddof=1) > 1e-12 else np.nan
    down = np.minimum(ex_net, 0.0)
    dd_std = float(np.sqrt(np.mean(down ** 2)))
    sortino = float((ex_net.mean() / dd_std) * np.sqrt(4.0)) if dd_std > 1e-12 else np.nan
    roll_max = q_cdf["nav_top_net"].cummax()
    max_dd = float(((q_cdf["nav_top_net"] / roll_max) - 1.0).min())

    summary = {
        "model": model_tag,
        "overlapping_cohorts": int(len(cdf)),
        "non_overlapping_quarters": int(len(q_cdf)),
        "mean_63d_top_net": float(q_cdf["top_net_63d"].mean()),
        "mean_63d_tri": float(q_cdf["nifty_tri_63d"].mean()),
        "mean_63d_long_short_spread": float(cdf["long_short_spread_63d"].mean()),
        "cagr_top_net": ann_ret,
        "cagr_nifty_tri": ann_tri,
        "ann_vol": ann_vol,
        "sharpe_net": sharpe,
        "sortino_net": sortino,
        "max_drawdown": max_dd,
    }
    return summary, q_cdf


def main():
    print(f"Loading SIRPS bundle from {DATA_DIR.resolve()}...")
    df = pd.read_parquet(DATA_DIR / "model_dataset.parquet")
    mkt = pd.read_parquet(DATA_DIR / "market_daily.parquet")
    all_cal_dates = sorted(mkt["date"].unique().tolist())

    print(f"Dataset shape: {df.shape} | Companies: {df['company_id'].nunique()} | Date range: {df['date'].min()} .. {df['date'].max()}")
    print(f"ESG-eligible rows (has_esg==True): {int(df['has_esg'].sum())} | 2026 Holdout rows: {int((df['date'] >= '2026-01-01').sum())}")

    families = ["Ridge", "RandomForest"] + (["XGBoost"] if HAS_XGB else [])
    non_esg_cols = [c for c in NON_ESG_FEATURES if c in df.columns]
    esg_cols_all = non_esg_cols + [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df.columns]

    # =========================================================
    # 1. EXPERIMENT A (RQ1): Non-ESG Walk-Forward 2019-2025
    # =========================================================
    folds_a = generate_purged_folds(df, all_cal_dates, list(range(2019, 2026)), include_holdout=True)
    exp_a_rows = []
    oos_preds_list = []

    for f in folds_a:
        tr = df.loc[f["train_idx"]]
        te = df.loc[f["test_idx"]]
        y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
        y_tr_wins = tr["y_excess"].clip(y_lo, y_hi).values
        y_te_raw = te["y_excess"].values

        # Baselines
        for bname, yhat in [
            ("Zero", np.zeros(len(te))),
            ("ExpandingMean", np.full(len(te), float(tr["y_excess"].mean()))),
        ]:
            sc = score_predictions(y_te_raw, yhat, te["date"])
            exp_a_rows.append({"experiment": "A", "fold": f["fold"], "is_holdout": f["is_holdout"], "model": bname, "seed": 0, "train_n": len(tr), "test_n": len(te), **sc})

        Xs_tr, Xs_te, _ = fit_transform_split(tr[SIMPLE_FACTOR_FEATURES], te[SIMPLE_FACTOR_FEATURES], scale=True)
        yhat_sf, _ = train_and_predict_family("Ridge", Xs_tr, y_tr_wins, Xs_te)
        exp_a_rows.append({"experiment": "A", "fold": f["fold"], "is_holdout": f["is_holdout"], "model": "SimpleFactorRidge", "seed": 0, "train_n": len(tr), "test_n": len(te), **score_predictions(y_te_raw, yhat_sf, te["date"])})

        for fam in families:
            seed_list = [42] if fam == "Ridge" else SEEDS
            X_tr_m, X_te_m, _ = fit_transform_split(tr[non_esg_cols], te[non_esg_cols], scale=(fam == "Ridge"))
            seed_preds = []
            for sd in seed_list:
                yhat, _ = train_and_predict_family(fam, X_tr_m, y_tr_wins, X_te_m, seed=sd)
                seed_preds.append(yhat)
                sc = score_predictions(y_te_raw, yhat, te["date"])
                exp_a_rows.append({"experiment": "A", "fold": f["fold"], "is_holdout": f["is_holdout"], "model": f"A_{fam}", "seed": sd, "train_n": len(tr), "test_n": len(te), **sc})
            ens_yhat = np.mean(seed_preds, axis=0)
            p_df = te[["company_id", "date", "entry_date", "target_end_date", "regime", "has_esg", "y_excess", "y_abs", "tri_log_ret_63d"]].copy()
            p_df["model"] = f"A_{fam}"
            p_df["fold"] = f["fold"]
            p_df["is_holdout"] = f["is_holdout"]
            p_df["yhat"] = ens_yhat
            oos_preds_list.append(p_df)

    df_exp_a = pd.DataFrame(exp_a_rows)
    df_exp_a.to_csv(OUT_DIR / "exp_a_metrics.csv", index=False)
    print("\n=== Experiment A Summary (2019-2025 Non-Holdout Mean) ===")
    print(df_exp_a[~df_exp_a["is_holdout"]].groupby("model")[["rmse", "mae", "oos_r2", "dir_acc", "rank_ic"]].mean().round(5).to_string())

    # =========================================================
    # 2. EXPERIMENTS A' vs B (RQ2): Matched ESG Sample
    # =========================================================
    df_esg = df[df["has_esg"] == True].copy().reset_index(drop=True)
    folds_ab = generate_purged_folds(df_esg, all_cal_dates, list(range(2023, 2026)), include_holdout=True)
    exp_ab_rows = []
    fi_rows = []
    esg_check_set = [c for c in ESG_INDICATORS if c in df_esg.columns]

    for f in folds_ab:
        tr = df_esg.loc[f["train_idx"]]
        te = df_esg.loc[f["test_idx"]]
        y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
        y_tr_wins = tr["y_excess"].clip(y_lo, y_hi).values
        y_te_raw = te["y_excess"].values

        for tag, cols, esg_chk in [("A_prime", non_esg_cols, None), ("B", esg_cols_all, esg_check_set)]:
            for fam in families:
                seed_list = [42] if fam == "Ridge" else SEEDS
                X_tr_m, X_te_m, used_cols = fit_transform_split(tr[cols], te[cols], scale=(fam == "Ridge"), esg_cols_check=esg_chk)
                seed_preds = []
                for sd in seed_list:
                    yhat, fi = train_and_predict_family(fam, X_tr_m, y_tr_wins, X_te_m, seed=sd)
                    seed_preds.append(yhat)
                    sc = score_predictions(y_te_raw, yhat, te["date"])
                    exp_ab_rows.append({"experiment": tag, "fold": f["fold"], "is_holdout": f["is_holdout"], "model": f"{tag}_{fam}", "family": fam, "seed": sd, "train_n": len(tr), "test_n": len(te), "n_features": len(used_cols), **sc})
                    if fi is not None and not f["is_holdout"] and sd == 42 and tag == "B":
                        for cn, imp in zip(used_cols, fi):
                            fi_rows.append({"fold": f["fold"], "family": fam, "feature": cn, "importance": float(imp)})
                ens_yhat = np.mean(seed_preds, axis=0)
                p_df = te[["company_id", "date", "entry_date", "target_end_date", "regime", "has_esg", "y_excess", "y_abs", "tri_log_ret_63d"]].copy()
                p_df["model"] = f"{tag}_{fam}"
                p_df["fold"] = f["fold"]
                p_df["is_holdout"] = f["is_holdout"]
                p_df["yhat"] = ens_yhat
                oos_preds_list.append(p_df)

    df_exp_ab = pd.DataFrame(exp_ab_rows)
    df_exp_ab.to_csv(OUT_DIR / "exp_ab_comparison.csv", index=False)
    if fi_rows:
        pd.DataFrame(fi_rows).groupby(["family", "feature"])["importance"].mean().reset_index().sort_values(["family", "importance"], ascending=[True, False]).to_csv(OUT_DIR / "feature_importance.csv", index=False)

    if not df_exp_ab.empty:
        print("\n=== Experiments A' vs B Matched-Sample Summary (2023-2025 Non-Holdout) ===")
        print(df_exp_ab[~df_exp_ab["is_holdout"]].groupby(["experiment", "family"])[["rmse", "mae", "oos_r2", "dir_acc", "rank_ic"]].mean().round(5).to_string())

    # =========================================================
    # 3. EXPERIMENT P: 100 Shuffled-ESG Placebos (Within-Year)
    # =========================================================
    placebo_fam = "XGBoost" if HAS_XGB else "RandomForest"
    placebo_rows = []
    if folds_ab:
        non_ho_ab = [f for f in folds_ab if not f["is_holdout"]]
        rng = np.random.default_rng(12345)
        real_b = df_exp_ab[(~df_exp_ab["is_holdout"]) & (df_exp_ab["model"] == f"B_{placebo_fam}")].copy()
        real_rmse = float(real_b["rmse"].mean()) if not real_b.empty else np.nan
        real_ic = float(real_b["rank_ic"].mean()) if not real_b.empty else np.nan

        df_esg_yr = df_esg.copy()
        df_esg_yr["yr"] = df_esg_yr["date"].str[:4]
        esg_shuffle_cols = [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df_esg_yr.columns]

        for p_idx in range(N_PERM):
            perm_df = df_esg_yr.copy()
            for _, idx_grp in perm_df.groupby("yr").groups.items():
                pos_idx = list(idx_grp)
                shuffled_order = rng.permutation(pos_idx)
                perm_df.loc[pos_idx, esg_shuffle_cols] = perm_df.loc[shuffled_order, esg_shuffle_cols].values
            f_rmses, f_ics = [], []
            for f in non_ho_ab:
                tr = perm_df.loc[f["train_idx"]]
                te = perm_df.loc[f["test_idx"]]
                y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
                y_tr_wins = tr["y_excess"].clip(y_lo, y_hi).values
                X_tr_m, X_te_m, _ = fit_transform_split(tr[esg_cols_all], te[esg_cols_all], scale=False, esg_cols_check=esg_check_set)
                yhat, _ = train_and_predict_family(placebo_fam, X_tr_m, y_tr_wins, X_te_m, seed=42)
                sc = score_predictions(te["y_excess"].values, yhat, te["date"])
                f_rmses.append(sc["rmse"])
                if pd.notna(sc["rank_ic"]):
                    f_ics.append(sc["rank_ic"])
            placebo_rows.append({
                "perm_id": p_idx + 1,
                "family": placebo_fam,
                "placebo_rmse": float(np.mean(f_rmses)),
                "placebo_rank_ic": float(np.mean(f_ics)) if f_ics else np.nan,
                "real_b_rmse": real_rmse,
                "real_b_rank_ic": real_ic,
            })
        df_placebo = pd.DataFrame(placebo_rows)
        df_placebo.to_csv(OUT_DIR / "exp_p_placebo.csv", index=False)
        p_val_rmse = float((df_placebo["placebo_rmse"] <= real_rmse).mean()) if pd.notna(real_rmse) else np.nan
        p_val_ic = float((df_placebo["placebo_rank_ic"] >= real_ic).mean()) if pd.notna(real_ic) else np.nan
        print(f"\n=== Experiment P ({N_PERM} ESG Shuffles, {placebo_fam}) ===")
        print(f"Real B RMSE={real_rmse:.5f} (placebo mean={df_placebo['placebo_rmse'].mean():.5f}, p={p_val_rmse:.3f})")
        print(f"Real B Rank-IC={real_ic:.4f} (placebo mean={df_placebo['placebo_rank_ic'].mean():.4f}, p={p_val_ic:.3f})")

    # =========================================================
    # 4. EXPERIMENT C & PORTFOLIO BACKTEST & 2026 HOLDOUT
    # =========================================================
    oos_all = pd.concat(oos_preds_list, ignore_index=True) if oos_preds_list else pd.DataFrame()
    if not oos_all.empty:
        # Conformal split quantile error bounds using expanding residual abs quantiles per model
        oos_all["abs_err"] = (oos_all["y_excess"] - oos_all["yhat"]).abs()
        oos_all = oos_all.sort_values(["model", "date", "company_id"]).reset_index(drop=True)
        oos_all["q80_halfwidth"] = oos_all.groupby("model")["abs_err"].transform(lambda s: s.expanding(min_periods=20).quantile(0.80).shift(1)).fillna(0.15)
        oos_all["pred_p10"] = oos_all["yhat"] - oos_all["q80_halfwidth"]
        oos_all["pred_p90"] = oos_all["yhat"] + oos_all["q80_halfwidth"]
        oos_all.to_parquet(OUT_DIR / "oos_predictions.parquet", index=False)

        # Regime-stratified performance
        reg_rows = []
        for (mod, reg), grp in oos_all[~oos_all["is_holdout"]].groupby(["model", "regime"]):
            sc = score_predictions(grp["y_excess"].values, grp["yhat"].values, grp["date"])
            reg_rows.append({"model": mod, "regime": reg, "n_obs": len(grp), **sc})
        pd.DataFrame(reg_rows).to_csv(OUT_DIR / "exp_c_regime_metrics.csv", index=False)

        # 2026 Holdout table
        ho_rows = []
        for mod, grp in oos_all[oos_all["is_holdout"]].groupby("model"):
            sc = score_predictions(grp["y_excess"].values, grp["yhat"].values, grp["date"])
            ho_rows.append({"model": mod, "n_obs": len(grp), **sc})
        pd.DataFrame(ho_rows).to_csv(OUT_DIR / "holdout_2026_metrics.csv", index=False)

        # Portfolio backtests (non-holdout OOS)
        bt_summaries = []
        bt_curves = []
        for mod in sorted(oos_all["model"].unique()):
            bs, q_cdf = run_portfolio_backtest(oos_all[~oos_all["is_holdout"]], mkt, mod)
            if bs:
                bt_summaries.append(bs)
                q_cdf["model"] = mod
                bt_curves.append(q_cdf)
        if bt_summaries:
            pd.DataFrame(bt_summaries).to_csv(OUT_DIR / "backtest_summary.csv", index=False)
            pd.concat(bt_curves, ignore_index=True).to_csv(OUT_DIR / "backtest_equity_curve.csv", index=False)
            print("\n=== Portfolio Backtest Summary (Net of 20bps/side) ===")
            print(pd.DataFrame(bt_summaries).round(4).to_string(index=False))

    print(f"\nALL KAGGLE OUTPUTS SAVED TO: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
