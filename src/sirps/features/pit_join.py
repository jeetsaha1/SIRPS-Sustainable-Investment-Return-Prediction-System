"""Assemble point-in-time model_dataset with 252-day warm-up and 5-day sampling (Section 3, 7, 9)."""

import pandas as pd

from sirps.common.paths import INTERIM_DIR, PROCESSED_DIR
from sirps.common.schemas import save_dual, validate_columns
from sirps.data.calendar import TradingCalendar
from sirps.features.technical import compute_technical_features
from sirps.features.market import compute_market_features
from sirps.features.fundamental import compute_fundamental_features_pit
from sirps.features.esg import compute_esg_features_pit
from sirps.features.targets import compute_targets


def build_model_dataset(warmup_days: int = 252, sample_every: int = 5) -> dict:
    """Build full daily feature store and 5-day sampled model_dataset."""
    cal = TradingCalendar.load()
    cal_df = pd.read_parquet(INTERIM_DIR / "trading_calendar.parquet")
    prices_df = pd.read_parquet(INTERIM_DIR / "prices_daily.parquet")
    mkt_df = pd.read_parquet(INTERIM_DIR / "market_daily.parquet")
    regime_df = pd.read_parquet(PROCESSED_DIR / "regime_daily.parquet")

    tech = compute_technical_features(prices_df, mkt_df)
    mkt_feat = compute_market_features(mkt_df, regime_df)
    fund = compute_fundamental_features_pit(prices_df, cal)
    esg = compute_esg_features_pit(prices_df, cal)
    tgt = compute_targets(prices_df, mkt_df, entry_lag=1, exit_lag=64)

    # Merge on (company_id, date)
    df = (
        tech.merge(cal_df[["date", "trading_day_index"]], on="date", how="left")
        .merge(mkt_feat, on="date", how="left")
        .merge(fund, on=["company_id", "date"], how="left")
        .merge(esg, on=["company_id", "date"], how="left")
        .merge(tgt, on=["company_id", "date"], how="left")
    )
    df["feature_asof_date"] = df["date"]

    # Drop 252-day warm-up per company and enforce documented company_master historical entry_date
    df = df.sort_values(["company_id", "trading_day_index"]).reset_index(drop=True)
    df["company_day_idx"] = df.groupby("company_id").cumcount()
    cm_path = PROCESSED_DIR / "company_master.parquet"
    if cm_path.exists():
        cm = pd.read_parquet(cm_path)[["company_id", "entry_date"]].rename(columns={"entry_date": "cm_entry_date"})
        df = df.merge(cm, on="company_id", how="left")
        elig_mask = df["cm_entry_date"].isna() | (df["date"] >= df["cm_entry_date"])
        df = df.drop(columns=["cm_entry_date"])
    else:
        elig_mask = pd.Series(True, index=df.index)
    post_warmup = df[(df["company_day_idx"] >= warmup_days) & elig_mask].copy()

    save_dual(post_warmup, PROCESSED_DIR / "model_dataset_daily")

    # Latest unmatured features snapshot (for inspection / forecasting)
    latest_feats = post_warmup.groupby("company_id", as_index=False).tail(1).reset_index(drop=True)
    save_dual(latest_feats, PROCESSED_DIR / "latest_features")

    # Sample every 5 trading days on matured targets (y_excess not null)
    matured = post_warmup.dropna(subset=["y_excess", "entry_date", "target_end_date"]).copy()
    sampled = matured[(matured["trading_day_index"] % sample_every) == 0].reset_index(drop=True)

    validate_columns(sampled, "model_dataset")
    save_dual(sampled, PROCESSED_DIR / "model_dataset")

    return {
        "daily_post_warmup_rows": len(post_warmup),
        "matured_daily_rows": len(matured),
        "sampled_model_rows": len(sampled),
        "sampled_date_min": str(sampled["date"].min()),
        "sampled_date_max": str(sampled["date"].max()),
        "esg_eligible_sampled_rows": int(sampled["has_esg"].sum()),
    }
