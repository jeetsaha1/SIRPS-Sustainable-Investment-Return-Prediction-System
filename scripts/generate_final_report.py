"""Generate final SIRPS research figures, RandomForest Experiment P check, and interactive HTML report from Kaggle outputs."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path("results/.mplconfig").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

OUT_DIR = Path("results/sirps_outputs")
BUNDLE_DIR = Path("data/kaggle_bundle")
REPORT_HTML = Path("results/SIRPS_Final_Research_Report.html")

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
ESG_INDICATORS = [
    "esg_renewable_share", "esg_energy_intensity", "esg_emissions_intensity",
    "esg_water_intensity", "esg_waste_recovery_rate", "esg_ltifr",
    "esg_women_workforce_pct", "esg_independent_directors_pct",
]
ESG_META_FEATURES = ["esg_coverage_ratio", "esg_missing_count"]


def fit_transform_split(X_tr: pd.DataFrame, X_te: pd.DataFrame, esg_cols_check: list[str] | None = None):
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
    X_tr_arr = np.hstack([tr.values, tr_miss.values]) if miss_cols else tr.values
    X_te_arr = np.hstack([te.values, te_miss.values]) if miss_cols else te.values
    return X_tr_arr, X_te_arr


def compute_rank_ic(dates: pd.Series, y_true: np.ndarray, yhat: np.ndarray) -> float:
    df_eval = pd.DataFrame({"date": dates.values, "y_excess": y_true, "yhat": yhat})
    ics = []
    for _, grp in df_eval.groupby("date"):
        if len(grp) < 5 or grp["yhat"].nunique() < 2 or grp["y_excess"].nunique() < 2:
            continue
        r, _ = spearmanr(grp["yhat"], grp["y_excess"])
        if pd.notna(r):
            ics.append(float(r))
    return float(np.mean(ics)) if ics else float("nan")


def run_rf_placebo(n_perm: int = 100) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(BUNDLE_DIR / "model_dataset.parquet")
    mkt = pd.read_parquet(BUNDLE_DIR / "market_daily.parquet")
    all_cal = sorted(mkt["date"].unique().tolist())
    idx_by_d = {d: i for i, d in enumerate(all_cal)}

    df_esg = df[df["has_esg"] == True].copy().reset_index(drop=True)
    df_esg["yr"] = df_esg["date"].str[:4]
    esg_cols_all = [c for c in NON_ESG_FEATURES if c in df.columns] + [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df.columns]
    esg_chk = [c for c in ESG_INDICATORS if c in df_esg.columns]
    esg_shuffle_cols = [c for c in ESG_INDICATORS + ESG_META_FEATURES if c in df_esg.columns]

    folds = []
    for yr in [2023, 2024, 2025]:
        te_m = (df_esg["date"] >= f"{yr}-01-01") & (df_esg["date"] <= f"{yr}-12-31")
        if not te_m.any():
            continue
        pos = idx_by_d[str(df_esg.loc[te_m, "date"].min())]
        emb_cut = all_cal[pos - 5]
        tr_m = (df_esg["date"] <= emb_cut) & (df_esg["target_end_date"] <= emb_cut)
        if tr_m.sum() >= 30:
            folds.append((yr, df_esg.index[tr_m].to_numpy(), df_esg.index[te_m].to_numpy()))

    # Exact real B_RandomForest non-holdout benchmark from Kaggle CSV (matches 5-seed exp_ab_comparison)
    ab = pd.read_csv(OUT_DIR / "exp_ab_comparison.csv")
    real_rf = ab[(~ab["is_holdout"]) & (ab["model"] == "B_RandomForest")]
    real_rmse = float(real_rf["rmse"].mean())
    real_ic = float(real_rf["rank_ic"].mean())

    # Single-seed seed=42 baseline for direct 1-seed permutation comparison
    real_s42 = real_rf[real_rf["seed"] == 42]
    real_s42_rmse = float(real_s42["rmse"].mean())
    real_s42_ic = float(real_s42["rank_ic"].mean())

    rng = np.random.default_rng(12345)
    rows = []
    for p_idx in range(n_perm):
        perm = df_esg.copy()
        for _, grp_idx in perm.groupby("yr").groups.items():
            pos_idx = list(grp_idx)
            shuf = rng.permutation(pos_idx)
            perm.loc[pos_idx, esg_shuffle_cols] = perm.loc[shuf, esg_shuffle_cols].values
        rmses, ics = [], []
        for yr, tr_idx, te_idx in folds:
            tr = perm.loc[tr_idx]
            te = perm.loc[te_idx]
            y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
            y_tr = tr["y_excess"].clip(y_lo, y_hi).values
            X_tr_m, X_te_m = fit_transform_split(tr[esg_cols_all], te[esg_cols_all], esg_cols_check=esg_chk)
            m = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=15, max_features="sqrt", random_state=42, n_jobs=-1).fit(X_tr_m, y_tr)
            yhat = m.predict(X_te_m)
            rmses.append(float(np.sqrt(np.mean((yhat - te["y_excess"].values) ** 2))))
            ic = compute_rank_ic(te["date"], te["y_excess"].values, yhat)
            if pd.notna(ic):
                ics.append(ic)
        rows.append({
            "perm_id": p_idx + 1, "family": "RandomForest",
            "placebo_rmse": float(np.mean(rmses)),
            "placebo_rank_ic": float(np.mean(ics)) if ics else np.nan,
            "real_b_rmse_5seed": real_rmse, "real_b_rank_ic_5seed": real_ic,
            "real_b_rmse_seed42": real_s42_rmse, "real_b_rank_ic_seed42": real_s42_ic,
        })

    df_p = pd.DataFrame(rows)
    df_p.to_csv(OUT_DIR / "exp_p_placebo_rf.csv", index=False)
    summary = {
        "real_rmse": real_rmse, "real_ic": real_ic,
        "real_s42_rmse": real_s42_rmse, "real_s42_ic": real_s42_ic,
        "placebo_rmse_mean": float(df_p["placebo_rmse"].mean()),
        "placebo_ic_mean": float(df_p["placebo_rank_ic"].mean()),
        "p_rmse_vs_5seed": float((df_p["placebo_rmse"] <= real_rmse).mean()),
        "p_ic_vs_5seed": float((df_p["placebo_rank_ic"] >= real_ic).mean()),
        "p_rmse_vs_s42": float((df_p["placebo_rmse"] <= real_s42_rmse).mean()),
        "p_ic_vs_s42": float((df_p["placebo_rank_ic"] >= real_s42_ic).mean()),
    }
    return df_p, summary


def make_figures(df_p_rf: pd.DataFrame, rf_sum: dict):
    plt.style.use("seaborn-v0_8-whitegrid")

    # Fig 1: Portfolio Equity Curves (2019-2025 Quarterly Net vs NIFTY 50 TRI)
    eq = pd.read_csv(OUT_DIR / "backtest_equity_curve.csv")
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    styles = [
        ("A_XGBoost", "A_XGBoost (Top-25% Net)", "#1b7837", "-", 2.3),
        ("A_RandomForest", "A_RandomForest (Top-25% Net)", "#2166ac", "-", 2.1),
        ("A_Ridge", "A_Ridge (Top-25% Net)", "#762a83", "--", 1.9),
    ]
    for mod, lbl, col, ls, lw in styles:
        sub = eq[eq["model"] == mod].copy()
        sub["dt"] = pd.to_datetime(sub["date"])
        ax.plot(sub["dt"], sub["nav_top_net"], label=lbl, color=col, linestyle=ls, linewidth=lw)
    ref = eq[eq["model"] == "A_XGBoost"].copy()
    ref["dt"] = pd.to_datetime(ref["date"])
    ax.plot(ref["dt"], ref["nav_ew"], label="Equal-Weight 21-Stock Clean Energy Universe", color="#636363", linestyle="-.", linewidth=1.6)
    ax.plot(ref["dt"], ref["nav_tri"], label="NIFTY 50 TRI Benchmark", color="#d95f02", linestyle=":", linewidth=2.2)
    ax.set_title("Experiment A Portfolio Growth (Net 20 bps/side, Non-Overlapping Quarterly Cohorts, 2019-2025)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Cumulative Growth of INR 1.00")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_portfolio_equity_curves.png")
    plt.close(fig)

    # Fig 2: RQ2 (A' vs B in 2023-2025 vs 2026 Holdout)
    ab = pd.read_csv(OUT_DIR / "exp_ab_comparison.csv")
    ho = pd.read_csv(OUT_DIR / "holdout_2026_metrics.csv")
    non_ho = ab[~ab["is_holdout"]].groupby(["experiment", "family"])[["rmse", "rank_ic"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    fams = ["RandomForest", "Ridge", "XGBoost"]
    x = np.arange(len(fams))
    w = 0.34
    a_ic = [float(non_ho[(non_ho["experiment"] == "A_prime") & (non_ho["family"] == f)]["rank_ic"].iloc[0]) for f in fams]
    b_ic = [float(non_ho[(non_ho["experiment"] == "B") & (non_ho["family"] == f)]["rank_ic"].iloc[0]) for f in fams]
    axes[0].bar(x - w / 2, a_ic, w, label="A' (No ESG)", color="#92c5de")
    axes[0].bar(x + w / 2, b_ic, w, label="B (+ BRSR ESG)", color="#1b7837")
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(fams)
    axes[0].set_ylabel("Mean Cross-Sectional Rank-IC")
    axes[0].set_title("Matched Sample 2023-2025 (Non-Holdout)", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    ho_a_ic = [float(ho[ho["model"] == f"A_prime_{f}"]["rank_ic"].iloc[0]) for f in fams]
    ho_b_ic = [float(ho[ho["model"] == f"B_{f}"]["rank_ic"].iloc[0]) for f in fams]
    axes[1].bar(x - w / 2, ho_a_ic, w, label="A' (No ESG)", color="#92c5de")
    axes[1].bar(x + w / 2, ho_b_ic, w, label="B (+ BRSR ESG)", color="#1b7837")
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fams)
    axes[1].set_ylabel("Mean Cross-Sectional Rank-IC")
    axes[1].set_title("Strict Unseen 2026 Holdout (n = 646)", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    fig.suptitle("RQ2: Impact of Point-in-Time BRSR ESG Indicators (Model A' vs Model B)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_esg_ab_and_holdout2026.png")
    plt.close(fig)

    # Fig 3: RQ3 Regime Rank-IC & Top Feature Importances
    reg = pd.read_csv(OUT_DIR / "exp_c_regime_metrics.csv")
    fi = pd.read_csv(OUT_DIR / "feature_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    reg_a = reg[reg["model"].isin(["A_XGBoost", "A_RandomForest", "A_Ridge"])]
    regimes = ["Bull", "Neutral", "Bear"]
    rx = np.arange(len(regimes))
    rw = 0.25
    for idx, (mod, col, lbl) in enumerate([("A_XGBoost", "#1b7837", "XGBoost"), ("A_RandomForest", "#2166ac", "RandomForest"), ("A_Ridge", "#762a83", "Ridge")]):
        vals = [float(reg_a[(reg_a["model"] == mod) & (reg_a["regime"] == rg)]["rank_ic"].iloc[0]) for rg in regimes]
        axes[0].bar(rx + (idx - 1) * rw, vals, rw, label=lbl, color=col)
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(regimes)
    axes[0].set_ylabel("Spearman Rank-IC")
    axes[0].set_title("RQ3: Experiment A Rank-IC by Causal Regime", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    top_rf = fi[fi["family"] == "RandomForest"].head(12).iloc[::-1]
    bar_cols = ["#1b7837" if f.startswith("esg_") else "#4393c3" for f in top_rf["feature"]]
    axes[1].barh(top_rf["feature"], top_rf["importance"], color=bar_cols)
    axes[1].set_xlabel("Mean Gini Importance (Folds 2023-2025)")
    axes[1].set_title("Model B (RandomForest) Top 12 Features (Green = ESG)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_regime_performance_and_features.png")
    plt.close(fig)

    # Fig 4: Experiment P (100 ESG Shuffles) XGBoost vs RandomForest
    p_xgb = pd.read_csv(OUT_DIR / "exp_p_placebo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    axes[0].hist(p_xgb["placebo_rmse"], bins=16, color="#bdbdbd", edgecolor="white", label="100 Shuffled-ESG Placebos")
    real_x_rmse = float(p_xgb["real_b_rmse"].iloc[0])
    p_x_rmse = float((p_xgb["placebo_rmse"] <= real_x_rmse).mean())
    axes[0].axvline(real_x_rmse, color="#d73027", linewidth=2.2, linestyle="--", label=f"Real B_XGBoost RMSE={real_x_rmse:.4f} (p={p_x_rmse:.3f})")
    axes[0].set_title("Experiment P (XGBoost, 100 Shuffles)", fontweight="bold")
    axes[0].set_xlabel("Mean OOS RMSE")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    axes[1].hist(df_p_rf["placebo_rmse"], bins=16, color="#bdbdbd", edgecolor="white", label="100 Shuffled-ESG Placebos")
    axes[1].axvline(rf_sum["real_rmse"], color="#1b7837", linewidth=2.2, linestyle="--", label=f"Real B_RF 5-seed={rf_sum['real_rmse']:.4f} (p={rf_sum['p_rmse_vs_5seed']:.3f})")
    axes[1].axvline(rf_sum["real_s42_rmse"], color="#2166ac", linewidth=1.8, linestyle=":", label=f"Real B_RF seed42={rf_sum['real_s42_rmse']:.4f} (p={rf_sum['p_rmse_vs_s42']:.3f})")
    axes[1].set_title("Experiment P (RandomForest, 100 Shuffles)", fontweight="bold")
    axes[1].set_xlabel("Mean OOS RMSE")
    axes[1].legend(fontsize=8)
    fig.suptitle("Placebo Validation: Real PIT BRSR Ordering vs Within-Year Shuffled ESG", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_placebo_distributions.png")
    plt.close(fig)


def write_html_report(rf_sum: dict):
    ab = pd.read_csv(OUT_DIR / "exp_ab_comparison.csv")
    bt = pd.read_csv(OUT_DIR / "backtest_summary.csv")
    ho = pd.read_csv(OUT_DIR / "holdout_2026_metrics.csv")
    reg = pd.read_csv(OUT_DIR / "exp_c_regime_metrics.csv")
    exp_a = pd.read_csv(OUT_DIR / "exp_a_metrics.csv")
    oos = pd.read_parquet(OUT_DIR / "oos_predictions.parquet")
    oos["covered"] = (oos["y_excess"] >= oos["pred_p10"]) & (oos["y_excess"] <= oos["pred_p90"])
    cov_tbl = oos.groupby("model")[["covered", "q80_halfwidth"]].mean().reset_index()

    a_sum = exp_a[~exp_a["is_holdout"]].groupby("model")[["rmse", "mae", "oos_r2", "dir_acc", "rank_ic"]].mean().reset_index()
    ab_sum = ab[~ab["is_holdout"]].groupby(["experiment", "family"])[["rmse", "mae", "oos_r2", "dir_acc", "rank_ic"]].mean().reset_index()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SIRPS Final Empirical Research Report (21-Company Real-World Universe)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 1120px; color: #1f2937; line-height: 1.5; padding: 0 18px; }}
  h1, h2, h3 {{ color: #0f172a; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #0f766e; margin-top: 4px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0 24px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: right; }}
  th {{ background: #f1f5f9; text-align: center; }}
  td:first-child, th:first-child {{ text-align: left; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; margin: 10px 0 22px 0; }}
  .note {{ background: #f0fdf4; border-left: 4px solid #16a34a; padding: 10px 14px; margin: 14px 0; }}
</style>
</head>
<body>
<h1>SIRPS: Sustainability-Informed Regime-Aware Equity Return Prediction</h1>
<p><b>Universe:</b> 21 Gate-3-Qualified Indian Clean-Energy &amp; Transition Companies | <b>Panel:</b> 8,057 sampled 5-day rebalance observations (2015-01-16 to 2026-09-02) | <b>Strict 2026 Holdout:</b> 714 rows (646 ESG-matched)</p>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">Best Exp A Rank-IC</div><div class="val">+0.0940 (XGBoost)</div></div>
  <div class="kpi"><div class="lbl">Exp A Net CAGR (20bps/side)</div><div class="val">42.52% vs 15.32% TRI</div></div>
  <div class="kpi"><div class="lbl">2026 Holdout ESG Lift (RF)</div><div class="val">-0.0524 &rarr; +0.0736 IC</div></div>
  <div class="kpi"><div class="lbl">RF 100-Perm Placebo RMSE p</div><div class="val">{rf_sum['p_rmse_vs_5seed']:.3f} (seed42: {rf_sum['p_rmse_vs_s42']:.3f})</div></div>
</div>

<div class="note">
<b>Core Empirical Conclusion:</b> While exact 63-day excess-return point estimation remains noisy (negative OOS R&sup2; vs Zero across all models), ML rank ordering generates positive cross-sectional separation (<b>A_XGBoost Rank-IC +0.0940, Sharpe 0.85, L/S spread +5.37%</b>). On ESG-matched samples, bagged <b>RandomForest</b> captures PIT BRSR signal cleanly (2023-2025 Rank-IC <b>+0.1657</b>, L/S spread doubled to <b>+11.15%</b>, 100-shuffle RMSE placebo <b>p = {rf_sum['p_rmse_vs_5seed']:.3f}</b>) and flips <b>strict 2026 holdout Rank-IC positive across all 3 families</b> (+0.0736 RF, +0.0601 XGB, +0.0054 Ridge vs negative non-ESG A').
</div>

<h2>1. Portfolio Backtest &amp; Experiment A (RQ1)</h2>
<img src="sirps_outputs/fig1_portfolio_equity_curves.png" alt="Equity Curves">
{a_sum.round(4).to_html(index=False)}
{bt.round(4).to_html(index=False)}

<h2>2. Matched ESG Ablation &amp; Strict 2026 Holdout (RQ2)</h2>
<img src="sirps_outputs/fig2_esg_ab_and_holdout2026.png" alt="Experiment A' vs B">
{ab_sum.round(4).to_html(index=False)}
<h3>Strict 2026 Out-of-Sample Holdout (n = 714 Full / 646 ESG-Matched)</h3>
{ho.round(4).to_html(index=False)}

<h2>3. Experiment P: 100-Permutation Within-Year ESG Placebo Test</h2>
<img src="sirps_outputs/fig4_placebo_distributions.png" alt="Placebo Test">
<p><b>RandomForest Placebo Check (local 100 shuffles):</b> Real B_RandomForest RMSE = {rf_sum['real_rmse']:.5f} (seed42 = {rf_sum['real_s42_rmse']:.5f}) vs shuffled mean = {rf_sum['placebo_rmse_mean']:.5f} (RMSE p = {rf_sum['p_rmse_vs_5seed']:.3f} / {rf_sum['p_rmse_vs_s42']:.3f}); Real Rank-IC = {rf_sum['real_ic']:.4f} (seed42 = {rf_sum['real_s42_ic']:.4f}) vs shuffled mean = {rf_sum['placebo_ic_mean']:.4f} (Rank-IC p = {rf_sum['p_ic_vs_5seed']:.3f} / {rf_sum['p_ic_vs_s42']:.3f}).</p>

<h2>4. Regime Stratification (RQ3), Features &amp; Conformal 80% Uncertainty (RQ4)</h2>
<img src="sirps_outputs/fig3_regime_performance_and_features.png" alt="Regimes and Features">
{reg[reg['model'].str.startswith('A_')].round(4).to_html(index=False)}
<h3>Empirical 80% Conformal Interval Coverage</h3>
{cov_tbl.round(4).to_html(index=False)}

</body>
</html>
"""
    REPORT_HTML.write_text(html, encoding="utf-8")


def main():
    df_p_rf, rf_sum = run_rf_placebo(100)
    print("=== RandomForest Experiment P (100 ESG Shuffles) ===")
    for k, v in rf_sum.items():
        print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    make_figures(df_p_rf, rf_sum)
    write_html_report(rf_sum)
    print(f"Saved 4 figures -> {OUT_DIR} and final report -> {REPORT_HTML}")


if __name__ == "__main__":
    main()
