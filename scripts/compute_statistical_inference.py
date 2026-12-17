"""Compute Plan Sec 10 H1 (one-sided Clark-West on Ridge), Sec 13 (date-aggregated HAC lag=62 / 63d block bootstrap + Holm adjustment), and Sec 14 (1,000 random staggered 21d Top-5 portfolios @ 30 bps)."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

OOS_PATH = Path("results/sirps_outputs/oos_predictions.parquet")
MKT_PATH = Path("data/interim/market_daily.parquet")
OUT_DIR = Path("results/sirps_outputs")


def newey_west_tstat(diff: np.ndarray, max_lag: int = 12) -> tuple[float, float, float, float]:
    """Return (mean_diff, HAC_tstat, one_sided_p_gt0, two_sided_p) with Bartlett kernel."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mu = float(np.mean(d))
    u = d - mu
    var = float(np.dot(u, u) / n)
    L = min(max_lag, n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        cov = float(np.dot(u[lag:], u[:-lag]) / n)
        var += 2.0 * w * cov
    se = math.sqrt(max(var, 1e-18) / n)
    t_stat = mu / se
    p_one = float(1.0 - norm.cdf(t_stat))
    p_two = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    return mu, float(t_stat), p_one, p_two


def holm_adjust(p_vals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (Plan Sec 13)."""
    indexed = [(i, p) for i, p in enumerate(p_vals) if pd.notna(p)]
    indexed.sort(key=lambda x: x[1])
    m = len(indexed)
    out = [float("nan")] * len(p_vals)
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        out[orig_i] = running_max
    return out


def date_aggregate(df_sub: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dt, grp in df_sub.groupby("date", sort=True):
        if len(grp) < 4:
            continue
        r = float("nan")
        if len(grp) >= 5 and grp["yhat"].nunique() >= 2 and grp["y_excess"].nunique() >= 2:
            rv, _ = spearmanr(grp["yhat"], grp["y_excess"])
            if pd.notna(rv):
                r = float(rv)
        rows.append({
            "date": dt,
            "n_firms": len(grp),
            "mse_model": float(np.mean((grp["yhat"] - grp["y_excess"]) ** 2)),
            "mse_zero": float(np.mean(grp["y_excess"] ** 2)),
            "rank_ic": r,
            "yhat_arr": grp.sort_values("company_id")["yhat"].values,
            "y_arr": grp.sort_values("company_id")["y_excess"].values,
        })
    return pd.DataFrame(rows)


def block_bootstrap(arr: np.ndarray, n_boot: int = 1000, block_len: int = 13, seed: int = 42) -> tuple[float, float, float, float]:
    """63-trading-day moving-block bootstrap (~13 5d rebalance steps = 65 trading days)."""
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = min(block_len, n)
    n_blocks = int(math.ceil(n / b))
    means = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - b + 1), size=n_blocks)
        samp = np.concatenate([vals[s: s + b] for s in starts])[:n]
        means.append(float(np.mean(samp)))
    ms = np.asarray(means)
    return float(np.mean(vals)), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5)), float(np.mean(ms <= 0.0))


def run_inference() -> pd.DataFrame:
    oos = pd.read_parquet(OOS_PATH)
    mkt = pd.read_parquet(MKT_PATH)
    cal_dates = sorted(mkt["date"].unique().tolist())
    rows = []

    # Primary H1: One-sided Clark-West on Ridge (A'_Ridge vs B_Ridge, matched sample non-holdout & 2026 holdout)
    for split_lbl, is_ho in [("2023Q3-2025Q4 Non-Holdout", False), ("2026 Holdout", True)]:
        sub_a = oos[(oos["model"] == "A_prime_Ridge") & (oos["is_holdout"] == is_ho)]
        sub_b = oos[(oos["model"] == "B_Ridge") & (oos["is_holdout"] == is_ho)]
        if not sub_a.empty and not sub_b.empty:
            ca = date_aggregate(sub_a).rename(columns={"mse_model": "mse_a", "yhat_arr": "yhat_a", "rank_ic": "ic_a"})
            cb = date_aggregate(sub_b).rename(columns={"mse_model": "mse_b", "yhat_arr": "yhat_b", "rank_ic": "ic_b"})
            m = ca[["date", "mse_a", "yhat_a", "ic_a"]].merge(cb[["date", "mse_b", "yhat_b", "ic_b"]], on="date", how="inner")
            cw_adj = np.asarray([float(np.mean((r.yhat_a - r.yhat_b) ** 2)) for r in m.itertuples()], dtype=float)
            f_cw = (m["mse_a"].values - m["mse_b"].values) + cw_adj
            # Compute HAC both at step lag=12 (=60 trading days) and mapped onto daily calendar with lag=62
            mu_cw, t_cw, p_one_cw, _ = newey_west_tstat(f_cw, max_lag=min(12, max(2, len(m) // 3)))
            daily_s = pd.DataFrame({"date": m["date"], "f": f_cw}).set_index("date").reindex(cal_dates)["f"].fillna(0.0).values
            _, t_cw62, p_one_cw62, _ = newey_west_tstat(daily_s, max_lag=62)
            ic_m, ic_lo, ic_hi, p_ic = block_bootstrap((m["ic_b"] - m["ic_a"]).values, block_len=13)
            rows.append({
                "role": "PRIMARY_H1_CLARK_WEST" if not is_ho else "HOLDOUT_CLARK_WEST",
                "comparison": f"B_Ridge vs A'_Ridge ({split_lbl})",
                "test_type": "Clark-West 1-sided",
                "n_dates": len(m),
                "effect_msfe": mu_cw,
                "hac_tstat_step12": t_cw,
                "p_value": p_one_cw,
                "hac_tstat_daily62": t_cw62,
                "p_daily62": p_one_cw62,
                "mean_rank_ic_or_lift": ic_m,
                "ic_ci95_lo": ic_lo,
                "ic_ci95_hi": ic_hi,
                "ic_boot_p_le0": p_ic,
            })

    # Secondary non-nested comparisons (DM on A models vs Zero; B vs A' and B vs C identity control)
    sec_comps = []
    for mod in [m for m in ("A_RandomForest", "A_XGBoost", "A_Ridge") if m in oos["model"].values]:
        sub = oos[(oos["model"] == mod) & (~oos["is_holdout"])]
        cs = date_aggregate(sub)
        mu, t_s, _, p_two = newey_west_tstat(cs["mse_zero"].values - cs["mse_model"].values, max_lag=12)
        daily_s = pd.DataFrame({"date": cs["date"], "f": cs["mse_zero"].values - cs["mse_model"].values}).set_index("date").reindex(cal_dates)["f"].fillna(0.0).values
        _, t62, _, p62 = newey_west_tstat(daily_s, max_lag=62)
        ic_m, ic_lo, ic_hi, p_ic = block_bootstrap(cs["rank_ic"].values, block_len=13)
        sec_comps.append({
            "role": "SECONDARY_EXP_A",
            "comparison": f"{mod} vs Zero (2019-2025)",
            "test_type": "Diebold-Mariano 2-sided",
            "n_dates": len(cs), "effect_msfe": mu,
            "hac_tstat_step12": t_s, "p_value": p_two,
            "hac_tstat_daily62": t62, "p_daily62": p62,
            "mean_rank_ic_or_lift": ic_m, "ic_ci95_lo": ic_lo, "ic_ci95_hi": ic_hi, "ic_boot_p_le0": p_ic,
        })

    for split_lbl, is_ho in [("2023Q3-2025Q4 Non-Holdout", False), ("2026 Holdout", True)]:
        for fam in ("RandomForest", "XGBoost"):
            for base_tag in ("A_prime", "C"):
                m1_name, m2_name = f"{base_tag}_{fam}", f"B_{fam}"
                sub1 = oos[(oos["model"] == m1_name) & (oos["is_holdout"] == is_ho)]
                sub2 = oos[(oos["model"] == m2_name) & (oos["is_holdout"] == is_ho)]
                if sub1.empty or sub2.empty:
                    continue
                c1 = date_aggregate(sub1).rename(columns={"mse_model": "mse_1", "ic": "ic1", "rank_ic": "ic_1"})
                c2 = date_aggregate(sub2).rename(columns={"mse_model": "mse_2", "ic": "ic2", "rank_ic": "ic_2"})
                m = c1[["date", "mse_1", "ic_1"]].merge(c2[["date", "mse_2", "ic_2"]], on="date", how="inner")
                diff = m["mse_1"].values - m["mse_2"].values
                mu, t_s, p_one, _ = newey_west_tstat(diff, max_lag=min(12, max(2, len(m) // 3)))
                daily_s = pd.DataFrame({"date": m["date"], "f": diff}).set_index("date").reindex(cal_dates)["f"].fillna(0.0).values
                _, t62, p62, _ = newey_west_tstat(daily_s, max_lag=62)
                ic_m, ic_lo, ic_hi, p_ic = block_bootstrap((m["ic_2"] - m["ic_1"]).values, block_len=13)
                sec_comps.append({
                    "role": "SECONDARY_HOLDOUT" if is_ho else f"SECONDARY_ESG_VS_{base_tag.upper()}",
                    "comparison": f"{m2_name} vs {m1_name} ({split_lbl})",
                    "test_type": "Diebold-Mariano 1-sided",
                    "n_dates": len(m), "effect_msfe": mu,
                    "hac_tstat_step12": t_s, "p_value": p_one,
                    "hac_tstat_daily62": t62, "p_daily62": p62,
                    "mean_rank_ic_or_lift": ic_m, "ic_ci95_lo": ic_lo, "ic_ci95_hi": ic_hi, "ic_boot_p_le0": p_ic,
                })

    if sec_comps:
        adj_ps = holm_adjust([r["p_value"] for r in sec_comps])
        for r, ap in zip(sec_comps, adj_ps):
            r["holm_adjusted_p"] = ap
    for r in rows:
        r["holm_adjusted_p"] = r["p_value"]  # Primary pre-specified H1 not Holm-penalized

    df_inf = pd.DataFrame(rows + sec_comps)
    df_inf.to_csv(OUT_DIR / "statistical_inference.csv", index=False)
    return df_inf


def run_random_staggered_benchmark(n_sims: int = 1000, cost_bps: float = 30.0) -> pd.DataFrame:
    """Plan Sec 14: 1,000 random Top-5 staggered 21-day cohort portfolios at 0.3% (30 bps) one-way cost."""
    oos = pd.read_parquet(OOS_PATH)
    mkt = pd.read_parquet(MKT_PATH)
    rf_map = mkt.set_index("date")["rbi_91d_tbill_pct"].to_dict()

    ref_mod = "A_XGBoost" if "A_XGBoost" in oos["model"].values else "A_RandomForest"
    sub = oos[(oos["model"] == ref_mod) & (~oos["is_holdout"])].sort_values(["date", "company_id"])
    launch_dates = sorted(sub["date"].unique().tolist())[::4]  # every ~21 trading days

    tc = 2.0 * (cost_bps / 10000.0)
    real_63d, rf_63d, pools = [], [], []
    for dt in launch_dates:
        grp = sub[sub["date"] == dt]
        if len(grp) < 5:
            continue
        top5 = grp.nlargest(5, "yhat")
        real_63d.append(float(np.mean(np.expm1(top5["y_abs"].values))) - tc)
        rf_63d.append((float(rf_map.get(dt, 6.5)) / 100.0) * (63.0 / 252.0))
        pools.append(np.expm1(grp["y_abs"].values))

    def _staggered_stats(cohort_63d: list[float]) -> tuple[float, float]:
        steps, rfs = [], []
        for i in range(len(cohort_63d)):
            act = cohort_63d[max(0, i - 2): i + 1]
            steps.append(float(np.mean([(1.0 + x) ** (1.0 / 3.0) - 1.0 for x in act])))
            rfs.append(float(np.mean(rf_63d[max(0, i - 2): i + 1]) / 3.0))
        sa = np.asarray(steps)
        ex = sa - np.asarray(rfs)
        nav = float(np.prod(1.0 + sa))
        cagr = nav ** (12.0 / len(sa)) - 1.0 if nav > 0 else float("nan")
        sh = float((ex.mean() / ex.std(ddof=1)) * math.sqrt(12.0)) if ex.std(ddof=1) > 1e-12 else float("nan")
        return cagr, sh

    real_cagr, real_sh = _staggered_stats(real_63d)
    rng = np.random.default_rng(2026)
    rand_rows = []
    for i in range(n_sims):
        r63 = [float(np.mean(rng.choice(p, size=5, replace=False))) - tc for p in pools]
        rc, rsh = _staggered_stats(r63)
        rand_rows.append({
            "sim_id": i + 1, "ref_model": ref_mod,
            "rand_cagr": rc, "rand_sharpe": rsh,
            "real_top5_cagr": real_cagr, "real_top5_sharpe": real_sh,
        })
    df_rand = pd.DataFrame(rand_rows)
    df_rand.to_csv(OUT_DIR / "random_benchmark_test.csv", index=False)
    return df_rand


def main():
    df_inf = run_inference()
    df_rand = run_random_staggered_benchmark(1000, 30.0)
    print("=== SECTION 10/13 STATISTICAL INFERENCE (CLARK-WEST / DM / HOLM / 63D BOOTSTRAP) ===")
    print(df_inf[["role", "comparison", "test_type", "n_dates", "effect_msfe", "p_value", "p_daily62", "holm_adjusted_p", "mean_rank_ic_or_lift", "ic_boot_p_le0"]].round(4).to_string(index=False))
    p_c = float((df_rand["rand_cagr"] >= df_rand["real_top5_cagr"].iloc[0]).mean())
    p_s = float((df_rand["rand_sharpe"] >= df_rand["real_top5_sharpe"].iloc[0]).mean())
    print(f"\n=== SECTION 14: {df_rand['ref_model'].iloc[0]} Top-5 Staggered 21d @ 30bps vs 1,000 Random ===")
    print(f"Real CAGR={df_rand['real_top5_cagr'].iloc[0]:.4f} (rand={df_rand['rand_cagr'].mean():.4f}, p={p_c:.3f}) | Real Sharpe={df_rand['real_top5_sharpe'].iloc[0]:.4f} (rand={df_rand['rand_sharpe'].mean():.4f}, p={p_s:.3f})")


if __name__ == "__main__":
    main()
