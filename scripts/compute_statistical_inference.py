"""Compute Section 13 formal statistical inference (HAC DM + block bootstrap) and Section 14 portfolio sensitivity / 1,000-random benchmarks."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

OOS_PATH = Path("results/sirps_outputs/oos_predictions.parquet")
MKT_PATH = Path("data/interim/market_daily.parquet")
OUT_DIR = Path("results/sirps_outputs")


def newey_west_tstat(diff: np.ndarray, max_lag: int = 12) -> tuple[float, float, float]:
    """Return (mean_diff, HAC_tstat, two_sided_p) using Bartlett kernel Newey-West SE."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(d))
    u = d - mu
    gamma0 = float(np.dot(u, u) / n)
    var = gamma0
    L = min(max_lag, n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        cov = float(np.dot(u[lag:], u[:-lag]) / n)
        var += 2.0 * w * cov
    se = math.sqrt(max(var, 1e-18) / n)
    t_stat = mu / se
    p_two = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    return mu, float(t_stat), p_two


def cohort_rank_ic(df_sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dt, grp in df_sub.groupby("date", sort=True):
        if len(grp) < 5 or grp["yhat"].nunique() < 2 or grp["y_excess"].nunique() < 2:
            continue
        r, _ = spearmanr(grp["yhat"], grp["y_excess"])
        mse_m = float(np.mean((grp["yhat"] - grp["y_excess"]) ** 2))
        mse_z = float(np.mean((0.0 - grp["y_excess"]) ** 2))
        if pd.notna(r):
            rows.append({"date": dt, "rank_ic": float(r), "mse_model": mse_m, "mse_zero": mse_z})
    return pd.DataFrame(rows)


def block_bootstrap_ic(ics: np.ndarray, n_boot: int = 1000, block_len: int = 13, seed: int = 42) -> tuple[float, float, float, float]:
    arr = np.asarray(ics, dtype=float)
    n = len(arr)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    b = min(block_len, n)
    n_blocks = int(math.ceil(n / b))
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - b + 1), size=n_blocks)
        sample = np.concatenate([arr[s:s + b] for s in starts])[:n]
        means.append(float(np.mean(sample)))
    ms = np.asarray(means)
    return float(np.mean(arr)), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5)), float(np.mean(ms <= 0.0))


def run_inference() -> pd.DataFrame:
    oos = pd.read_parquet(OOS_PATH)
    rows = []

    # 1. Experiment A models (non-holdout 2019-2025) vs Zero benchmark + Rank-IC bootstrap
    for mod in ["A_XGBoost", "A_RandomForest", "A_Ridge"]:
        sub = oos[(oos["model"] == mod) & (~oos["is_holdout"])]
        cs = cohort_rank_ic(sub)
        dm_mean, dm_t, dm_p = newey_west_tstat(cs["mse_zero"].values - cs["mse_model"].values, max_lag=12)
        ic_m, ic_lo, ic_hi, p_ic = block_bootstrap_ic(cs["rank_ic"].values)
        rows.append({
            "comparison": f"{mod} vs Zero (2019-2025)",
            "n_dates": len(cs),
            "mean_mse_gain": dm_mean,
            "dm_hac_tstat": dm_t,
            "dm_two_sided_p": dm_p,
            "mean_rank_ic": ic_m,
            "ic_ci95_lo": ic_lo,
            "ic_ci95_hi": ic_hi,
            "ic_boot_p_le0": p_ic,
        })

    # 2. Matched A' vs B (2023-2025 Non-Holdout and Strict 2026 Holdout)
    for label, is_ho in [("2023-2025 Non-Holdout", False), ("2026 Holdout", True)]:
        for fam in ["RandomForest", "XGBoost"]:
            sub_a = oos[(oos["model"] == f"A_prime_{fam}") & (oos["is_holdout"] == is_ho)]
            sub_b = oos[(oos["model"] == f"B_{fam}") & (oos["is_holdout"] == is_ho)]
            ca = cohort_rank_ic(sub_a).rename(columns={"rank_ic": "ic_a", "mse_model": "mse_a"})
            cb = cohort_rank_ic(sub_b).rename(columns={"rank_ic": "ic_b", "mse_model": "mse_b"})
            m = ca[["date", "ic_a", "mse_a"]].merge(cb[["date", "ic_b", "mse_b"]], on="date", how="inner")
            dm_m, dm_t, dm_p = newey_west_tstat(m["mse_a"].values - m["mse_b"].values, max_lag=6 if is_ho else 12)
            ic_m, ic_lo, ic_hi, p_ic = block_bootstrap_ic((m["ic_b"] - m["ic_a"]).values, block_len=4 if is_ho else 10)
            rows.append({
                "comparison": f"B_{fam} vs A'_{fam} ({label})",
                "n_dates": len(m),
                "mean_mse_gain": dm_m,
                "dm_hac_tstat": dm_t,
                "dm_two_sided_p": dm_p,
                "mean_rank_ic": ic_m,
                "ic_ci95_lo": ic_lo,
                "ic_ci95_hi": ic_hi,
                "ic_boot_p_le0": p_ic,
            })

    df_inf = pd.DataFrame(rows)
    df_inf.to_csv(OUT_DIR / "statistical_inference.csv", index=False)
    return df_inf


def run_random_portfolio_and_sensitivity() -> tuple[pd.DataFrame, pd.DataFrame]:
    oos = pd.read_parquet(OOS_PATH)
    mkt = pd.read_parquet(MKT_PATH)
    rf_map = mkt.set_index("date")["rbi_91d_tbill_pct"].to_dict()

    # Non-overlapping quarterly dates from A_XGBoost (2019-2025)
    sub_xgb = oos[(oos["model"] == "A_XGBoost") & (~oos["is_holdout"])].sort_values(["date", "company_id"])
    all_dates = sorted(sub_xgb["date"].unique().tolist())
    q_dates = all_dates[::13]
    q_df = sub_xgb[sub_xgb["date"].isin(q_dates)].copy()

    # Exact A_XGBoost Top-5 at 20 bps/side
    tc20 = 2.0 * 0.0020
    real_rets, rfs = [], []
    by_dt = []
    for dt in q_dates:
        grp = q_df[q_df["date"] == dt]
        if len(grp) < 5:
            continue
        top5 = grp.nlargest(5, "yhat")
        real_rets.append(float(np.mean(np.expm1(top5["y_abs"].values))) - tc20)
        rfs.append((float(rf_map.get(dt, 6.5)) / 100.0) * (63.0 / 252.0))
        by_dt.append(np.expm1(grp["y_abs"].values))

    real_arr = np.asarray(real_rets)
    rf_arr = np.asarray(rfs)
    n_q = len(real_arr)
    real_cagr = float(np.prod(1.0 + real_arr) ** (4.0 / n_q) - 1.0)
    real_ex = real_arr - rf_arr
    real_sharpe = float((real_ex.mean() / real_ex.std(ddof=1)) * math.sqrt(4.0))

    # 1,000 random Top-5 equal-weight portfolios at identical 20 bps/side friction
    rng = np.random.default_rng(2026)
    rand_rows = []
    for sim_i in range(1000):
        sim_rets = []
        for g_arr in by_dt:
            picks = rng.choice(g_arr, size=5, replace=False)
            sim_rets.append(float(np.mean(picks)) - tc20)
        ra = np.asarray(sim_rets)
        ex = ra - rf_arr
        cagr = float(np.prod(1.0 + ra) ** (4.0 / n_q) - 1.0)
        sh = float((ex.mean() / ex.std(ddof=1)) * math.sqrt(4.0))
        rand_rows.append({
            "sim_id": sim_i + 1, "rand_cagr": cagr, "rand_sharpe": sh,
            "rand_mean_63d": float(ra.mean()),
            "real_xgb_top5_cagr": real_cagr, "real_xgb_top5_sharpe": real_sharpe,
        })
    df_rand = pd.DataFrame(rand_rows)
    df_rand.to_csv(OUT_DIR / "random_benchmark_test.csv", index=False)

    # Cost & K sensitivity grid (Section 14: K=3, 5, 8 x Cost=10, 20, 30, 50 bps)
    sens_rows = []
    for mod in ["A_XGBoost", "A_RandomForest", "B_RandomForest"]:
        sub_m = oos[(oos["model"] == mod) & (~oos["is_holdout"])].sort_values(["date", "company_id"])
        dates_m = sorted(sub_m["date"].unique().tolist())[::13]
        for k in [3, 5, 8]:
            for bps in [10.0, 20.0, 30.0, 50.0]:
                tc = 2.0 * (bps / 10000.0)
                rets, rf_s = [], []
                for dt in dates_m:
                    grp = sub_m[sub_m["date"] == dt]
                    if len(grp) < k:
                        continue
                    top_k = grp.nlargest(k, "yhat")
                    rets.append(float(np.mean(np.expm1(top_k["y_abs"].values))) - tc)
                    rf_s.append((float(rf_map.get(dt, 6.5)) / 100.0) * (63.0 / 252.0))
                ra = np.asarray(rets)
                if len(ra) < 3:
                    continue
                nav = np.cumprod(1.0 + ra)
                cagr = float(nav[-1] ** (4.0 / len(ra)) - 1.0)
                ex = ra - np.asarray(rf_s)
                sh = float((ex.mean() / ex.std(ddof=1)) * math.sqrt(4.0)) if ex.std(ddof=1) > 1e-12 else float("nan")
                mdd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
                sens_rows.append({
                    "model": mod, "top_k": k, "cost_bps": bps, "quarters": len(ra),
                    "cagr_net": cagr, "sharpe_net": sh, "max_drawdown": mdd,
                })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "portfolio_sensitivity.csv", index=False)
    return df_rand, df_sens


def main():
    df_inf = run_inference()
    df_rand, df_sens = run_random_portfolio_and_sensitivity()
    print("=== SECTION 13: STATISTICAL INFERENCE (HAC DM & BLOCK BOOTSTRAP) ===")
    print(df_inf.round(4).to_string(index=False))
    p_cagr = float((df_rand["rand_cagr"] >= df_rand["real_xgb_top5_cagr"].iloc[0]).mean())
    p_sh = float((df_rand["rand_sharpe"] >= df_rand["real_xgb_top5_sharpe"].iloc[0]).mean())
    print(f"\n=== SECTION 14: A_XGBoost Top-5 vs 1,000 RANDOM CLEAN-ENERGY PORTFOLIOS (20 bps/side) ===")
    print(f"Real Top-5 CAGR={df_rand['real_xgb_top5_cagr'].iloc[0]:.4f} vs Random mean={df_rand['rand_cagr'].mean():.4f} (p={p_cagr:.3f})")
    print(f"Real Top-5 Sharpe={df_rand['real_xgb_top5_sharpe'].iloc[0]:.4f} vs Random mean={df_rand['rand_sharpe'].mean():.4f} (p={p_sh:.3f})")
    print(f"\nSaved sensitivity grid ({len(df_sens)} rows) -> results/sirps_outputs/portfolio_sensitivity.csv")


if __name__ == "__main__":
    main()
