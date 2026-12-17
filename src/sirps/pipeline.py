"""End-to-end local real-world pilot pipeline and visual audit generator."""

import json
import os
import shutil
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "results" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sirps.common.paths import (
    PROJECT_ROOT, RAW_PILOT_DIR, INTERIM_DIR, PROCESSED_DIR, KAGGLE_DIR, INSPECTION_DIR, ensure_dirs, get_raw_company_dir
)
from sirps.common.schemas import save_dual, validate_columns
from sirps.data.calendar import build_trading_calendar, TradingCalendar
from sirps.data.indices import build_shared_interim
from sirps.data.corporate_actions import build_corporate_actions
from sirps.data.prices import build_pilot_prices
from sirps.data.fundamentals import build_fundamentals_pit
from sirps.data.esg import build_esg_facts
from sirps.regime.classifier import build_regime_daily
from sirps.features.pit_join import build_model_dataset
from sirps.modeling.baselines import run_pilot_baselines

PILOT_SYMBOLS = ["TATAPOWER", "JSWENERGY"]


def get_universe_symbols() -> list[str]:
    """Return all downloaded Core Candidates (pilots + expanded universe)."""
    scr_path = PROCESSED_DIR / "universe_screening.csv"
    syms = list(PILOT_SYMBOLS)
    if scr_path.exists():
        scr = pd.read_csv(scr_path)
        core = scr[scr["screening_decision"].astype(str).str.startswith("CORE_CANDIDATE")]["symbol"].tolist()
        for s in core:
            if s not in syms and (get_raw_company_dir(s) / "prices_daily_nse.csv").exists():
                syms.append(s)
    return syms


def build_company_master(symbols: list[str], cal: TradingCalendar | None = None) -> pd.DataFrame:
    """Assemble company_master table with documented listing/warm-up and historical eligibility entry dates."""
    cal = cal or TradingCalendar.load()
    # Verified historical >=50% / transition milestones from archived Annual Reports (eligibility_record.json)
    documented_milestones = {
        "JSWENERGY": "2024-05-07",   # FY2023-24 AR verified >=50% operational renewable capacity (51.58%)
        "TATAPOWER": "2018-07-27",   # FY2017-18/FY18-19 AR transition milestone (33% clean gen + Solar/T&D)
    }
    rows = []
    for sym in symbols:
        raw_dir = get_raw_company_dir(sym)
        rec = json.loads((raw_dir / "eligibility_record.json").read_text(encoding="utf-8"))
        px_raw = pd.read_csv(raw_dir / "prices_daily_nse.csv", usecols=["date"])
        first_dt = str(px_raw["date"].min())
        warmup_entry = cal.shift(cal.next_trading_day(first_dt, buffer_days=0) or first_dt, 252) or first_dt
        mile = documented_milestones.get(sym)
        elig_entry = max(warmup_entry, mile) if mile else warmup_entry

        rc = rec.get("rule_checks", {})
        bee = rec.get("business_eligibility_evidence", {})
        adtv_med = rc.get("adtv_252d_median_cr", rc.get("adtv_252d_mean_cr", np.nan))
        rows.append({
            "company_id": sym,
            "name": rec.get("company_name", sym),
            "isin": rec.get("isin", ""),
            "nse_symbol": rec.get("nse_symbol", sym),
            "bse_code": str(rec.get("bse_code", "")),
            "sector": rec.get("sector", ""),
            "sub_sector": rec.get("universe_bucket", "Power Generation, T&D & Renewables"),
            "universe_group": "pilot_candidate" if sym in PILOT_SYMBOLS else rec.get("screening_decision", "core_candidate"),
            "eligibility_status": rec.get("pilot_status", "CORE_CANDIDATE_SCREENED"),
            "eligibility_evidence": bee.get("approved_activity_category", rec.get("approval_signoff", {}).get("signoff_note", "")),
            "entry_date": elig_entry,
            "exit_date": None,
            "adtv_252d_median_cr": float(adtv_med) if pd.notna(adtv_med) else np.nan,
            "reviewer_1": rec.get("approval_signoff", {}).get("reviewer_1", "PENDING"),
            "reviewer_2": rec.get("approval_signoff", {}).get("reviewer_2", "PENDING"),
        })
    df = pd.DataFrame(rows)
    validate_columns(df, "company_master")
    save_dual(df, PROCESSED_DIR / "company_master")
    return df


def _generate_visual_audit(reg_df: pd.DataFrame, prices_df: pd.DataFrame, model_df: pd.DataFrame, folds_df: pd.DataFrame) -> None:
    """Create PNG charts + HTML/Markdown visual inspection report in results/pilot_inspection/."""
    # Chart 1: NIFTY 50 + Causal Regimes
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    dates = pd.to_datetime(reg_df["date"])
    ax1.plot(dates, reg_df["close"], label="NIFTY 50 Close", color="#1f4e79", lw=1.2)
    ax1.plot(dates, reg_df["ma50"], label="MA50", color="#e67e22", lw=0.9, alpha=0.85)
    ax1.plot(dates, reg_df["ma200"], label="MA200", color="#8e44ad", lw=1.0, alpha=0.85)

    color_map = {"Bull": "#2ecc71", "Neutral": "#95a5a6", "Bear": "#e74c3c"}
    for state, col in color_map.items():
        mask = reg_df["confirmed_regime"] == state
        ax1.fill_between(dates, reg_df["close"].min() * 0.95, reg_df["close"].max() * 1.03, where=mask, color=col, alpha=0.14, label=f"Regime: {state}")
    ax1.set_title("NIFTY 50 Causal Market Regimes (10-Day Confirmation, 2014–2026)")
    ax1.set_ylabel("Index Level")
    ax1.legend(loc="upper left", ncol=3, fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(dates, reg_df["drawdown_252"] * 100, color="#c0392b", lw=1.0)
    ax2.axhline(-15, color="red", ls="--", lw=0.8, label="Bear Severe (-15%)")
    ax2.axhline(-10, color="orange", ls="--", lw=0.8, label="Trend Bear / Bull Floor (-10%)")
    ax2.set_ylabel("252d Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(INSPECTION_DIR / "01_nifty50_causal_regimes.png", dpi=150)
    plt.close(fig)

    # Chart 2: Representative Total-Return Indices vs NIFTY 50 TRI (2014–2026)
    mkt = pd.read_parquet(INTERIM_DIR / "market_daily.parquet")
    fig, ax = plt.subplots(figsize=(12, 5))
    m_dates = pd.to_datetime(mkt["date"])
    tri_idx = mkt["nifty_tri_close"] / mkt["nifty_tri_close"].iloc[0] * 100
    ax.plot(m_dates, tri_idx, label="NIFTY 50 TRI (Base=100)", color="#2c3e50", lw=1.8, ls="--")
    plot_syms = [s for s in ["TATAPOWER", "JSWENERGY", "SUZLON", "NHPC", "WABAG", "PRAJIND"] if s in prices_df["company_id"].values]
    palette = ["#2980b9", "#27ae60", "#e67e22", "#8e44ad", "#16a085", "#c0392b"]
    for sym, col in zip(plot_syms, palette):
        sub = prices_df[prices_df["company_id"] == sym].sort_values("date")
        s_dates = pd.to_datetime(sub["date"])
        s_idx = sub["adj_close"] / sub["adj_close"].iloc[0] * 100
        ax.plot(s_dates, s_idx, label=f"{sym} Adj (Base=100)", color=col, lw=1.2)
    ax.set_title("Selected Full-History Core Stocks Total-Return Adjusted Price vs NIFTY 50 TRI (2014–2026)")
    ax.set_ylabel("Rebased Total Return Index (Start = 100)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(INSPECTION_DIR / "02_pilot_adjusted_vs_tri.png", dpi=150)
    plt.close(fig)

    # Chart 3: 63-Day Forward Excess Return Distribution by Regime (Universe)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.hist(model_df["y_excess"] * 100, bins=40, alpha=0.75, color="#2980b9", edgecolor="white")
    ax1.axvline(0, color="black", ls="--", lw=1)
    ax1.set_title(f"63-Day Excess Log Return Distribution ({model_df['company_id'].nunique()} Stocks)")
    ax1.set_xlabel("y_excess (%)")
    ax1.grid(alpha=0.25)

    reg_stats = model_df.groupby("regime")["y_excess"].agg(["mean", "median"]).reindex(["Bull", "Neutral", "Bear"]) * 100
    reg_stats.plot(kind="bar", ax=ax2, color=["#2980b9", "#27ae60"])
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_title("Mean & Median 63-Day Excess Return by Start Regime")
    ax2.set_ylabel("y_excess (%)")
    ax2.tick_params(axis="x", rotation=0)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(INSPECTION_DIR / "03_target_distribution_by_regime.png", dpi=150)
    plt.close(fig)

    # Chart 4: Feature Missingness & Pilot Walk-Forward RMSE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    key_cols = [
        "mom_12_1", "beta_126d", "rev_growth_yoy", "roe", "debt_to_equity",
        "book_to_price", "log_market_cap", "esg_renewable_share", "esg_emissions_intensity", "esg_independent_directors_pct"
    ]
    avail_pct = [100.0 * model_df[c].notna().mean() for c in key_cols]
    ax1.barh(key_cols[::-1], avail_pct[::-1], color="#34495e")
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Non-Null Coverage (%)")
    ax1.set_title("Feature Availability Across Sampled Rows (2015–2026)")
    ax1.grid(alpha=0.25, axis="x")

    piv_rmse = folds_df.pivot(index="fold", columns="model", values="rmse")
    piv_rmse.plot(kind="bar", ax=ax2)
    ax2.set_title("Pilot Non-ESG Walk-Forward RMSE (2019–2025)")
    ax2.set_ylabel("RMSE (log excess return)")
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(INSPECTION_DIR / "04_feature_coverage_and_pilot_rmse.png", dpi=150)
    plt.close(fig)

    # Build self-contained HTML inspection dashboard
    esg_df = pd.read_parquet(INTERIM_DIR / "esg_facts.parquet")
    overall_rmse = folds_df.groupby("model")[["rmse", "mae", "dir_acc"]].mean().round(5).reset_index()

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SIRPS Pilot Local Pipeline Audit</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; margin: 28px; background: #f7f9fc; color: #1f2937; }}
h1, h2 {{ color: #0f3d5e; }}
.card {{ background: #fff; border-radius: 8px; padding: 18px 22px; margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
th, td {{ border: 1px solid #d1d5db; padding: 6px 9px; text-align: left; }}
th {{ background: #0f3d5e; color: #fff; }}
img {{ max-width: 100%; border: 1px solid #e5e7eb; border-radius: 6px; margin-top: 8px; }}
.note {{ background: #eef6fc; border-left: 4px solid #0f3d5e; padding: 10px 14px; margin: 10px 0; }}
</style></head><body>
<h1>SIRPS Real-World {model_df['company_id'].nunique()}-Company Core Universe — Local Pipeline Audit</h1>
<div class="note">
<strong>Scope:</strong> {model_df['company_id'].nunique()} Core NSE Sustainability Companies, 2014-01-01 to 2026-12-11 (latest matured 63d target as-of: 2026-09-08).
This local stage completes cleaning, causal regimes, PIT joins, feature/target generation, leakage verification, local non-ESG walk-forward baselines, and full Kaggle experiment packaging.
</div>
<div class="card">
<h2>1. Sampled Model Dataset Overview</h2>
<p><strong>Total sampled rows (every 5 trading days, post-252d warm-up, matured targets):</strong> {len(model_df)} rows
({model_df['date'].min()} to {model_df['date'].max()}) | <strong>ESG-eligible rows (&ge;60% coverage):</strong> {int(model_df['has_esg'].sum())}</p>
<p><strong>Holdout rows (&ge; 2026-01-01, untouched by 2019–2025 folds):</strong> {int((model_df['date'] >= '2026-01-01').sum())}</p>
{model_df.groupby('company_id').agg(rows=('date','count'), start=('date','min'), end=('date','max'), esg_rows=('has_esg','sum'), mean_y_excess=('y_excess','mean')).round(4).to_html()}
</div>
<div class="card">
<h2>2. Causal Market Regimes (NIFTY 50, 10-Day Confirmation)</h2>
<img src="01_nifty50_causal_regimes.png" alt="Regimes"/>
</div>
<div class="card">
<h2>3. Split/Dividend Adjusted Stock Performance vs NIFTY 50 TRI</h2>
<img src="02_pilot_adjusted_vs_tri.png" alt="Adjusted Prices"/>
</div>
<div class="card">
<h2>4. Extracted Point-in-Time BRSR ESG &amp; Governance Coverage Summary</h2>
{esg_df.groupby(['company_id','fiscal_year']).agg(values_reported=('status', lambda s: int((s=='VALUE').sum())), nr_count=('status', lambda s: int((s=='NR').sum())), nc_count=('status', lambda s: int((s=='NC').sum())), filed_ts=('filed_timestamp','first'), available_date=('available_date','max')).reset_index().to_html(index=False)}
</div>
<div class="card">
<h2>5. Targets &amp; Pilot Non-ESG Walk-Forward Baselines (2019–2025)</h2>
<img src="03_target_distribution_by_regime.png" alt="Targets"/>
<img src="04_feature_coverage_and_pilot_rmse.png" alt="Coverage & RMSE"/>
<h3>Mean Walk-Forward Metrics Across 2019–2025 Folds (2-Company Pilot Smoke Check)</h3>
{overall_rmse.to_html(index=False)}
</div>
</body></html>"""
    (INSPECTION_DIR / "pilot_audit_report.html").write_text(html, encoding="utf-8")


def export_kaggle_bundle() -> list[str]:
    """Package processed Parquet/CSV tables + full Kaggle Experiments A/A'/B/C/P training script."""
    files_to_copy = [
        PROCESSED_DIR / "model_dataset.parquet",
        PROCESSED_DIR / "model_dataset.csv",
        PROCESSED_DIR / "regime_daily.parquet",
        PROCESSED_DIR / "company_master.parquet",
        PROCESSED_DIR / "company_master.csv",
        INTERIM_DIR / "market_daily.parquet",
        INTERIM_DIR / "esg_facts.parquet",
        INTERIM_DIR / "esg_facts.csv",
        PROJECT_ROOT / "scripts" / "kaggle_train_full.py",
    ]
    copied = []
    for src in files_to_copy:
        if src.exists():
            shutil.copy2(src, KAGGLE_DIR / src.name)
            copied.append(src.name)

    kaggle_script = '''"""SIRPS Kaggle Heavy Modeling Starter (Experiment A, A', B, C, P).
Upload the contents of data/kaggle_bundle/ as a Kaggle Dataset and attach it to your notebook.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

DATA_DIR = Path("/kaggle/input/sirps-dataset") if Path("/kaggle/input/sirps-dataset").exists() else Path(".")
df = pd.read_parquet(DATA_DIR / "model_dataset.parquet")
print("Loaded model_dataset:", df.shape, "date range:", df["date"].min(), "..", df["date"].max())
print("ESG eligible rows:", int(df["has_esg"].sum()), "Holdout >=2026 rows:", int((df["date"] >= "2026-01-01").sum()))

# Note: Run full 15-30 company universe here once Gate 3 data expansion is complete!
# Experiment A: expanding annual walk-forward 2019-2025 with 63-day purge + 5-day embargo.
# Experiment A'/B/C/P: matched rows where has_esg == True, 100 within-year ESG permutations for P.
'''
    (KAGGLE_DIR / "kaggle_train_starter.py").write_text(kaggle_script, encoding="utf-8")
    copied.append("kaggle_train_starter.py")
    return copied


def run_local_pipeline(symbols: list[str] | None = None) -> dict:
    """Execute the full local real-world pipeline up to Kaggle handoff."""
    ensure_dirs()
    symbols = symbols or get_universe_symbols()
    print(f"[0/7] Running local SIRPS pipeline across {len(symbols)} companies: {symbols}", flush=True)
    print("[1/7] Calendar & shared market indices...", flush=True)
    cal_df = build_trading_calendar()
    cal = TradingCalendar(cal_df["date"].tolist())
    mkt_info = build_shared_interim(cal_df)
    print("[2/7] Corporate actions & prices...", flush=True)
    ca_df = build_corporate_actions(symbols)
    prices_df, px_qa = build_pilot_prices(symbols, cal_df, ca_df)
    print("[3/7] Point-in-time fundamentals...", flush=True)
    fin_info = build_fundamentals_pit(symbols, cal)
    print("[4/7] Multi-year BRSR ESG & board facts...", flush=True)
    esg_df = build_esg_facts(symbols, cal)
    comp_df = build_company_master(symbols)
    print("[5/7] Causal market regimes & model dataset...", flush=True)
    reg_df, reg_info = build_regime_daily()
    ds_info = build_model_dataset(warmup_days=252, sample_every=5)
    print("[6/7] Pilot walk-forward baselines...", flush=True)
    preds_df, folds_df = run_pilot_baselines()

    print("[7/7] Visual audit & Kaggle bundle export...", flush=True)
    model_df = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    _generate_visual_audit(reg_df, prices_df, model_df, folds_df)
    kaggle_files = export_kaggle_bundle()

    summary = {
        "market_info": mkt_info,
        "prices_qa": px_qa,
        "fundamentals_info": fin_info,
        "esg_facts_rows": len(esg_df),
        "company_master_rows": len(comp_df),
        "regime_info": reg_info,
        "dataset_info": ds_info,
        "pilot_fold_metrics_rows": len(folds_df),
        "kaggle_bundle_files": kaggle_files,
    }
    (INSPECTION_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_local_pipeline()
    print(json.dumps(out, indent=2))
