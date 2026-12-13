"""Shared index, India VIX, sector index, and RBI T-bill cleaning."""

import pandas as pd

from sirps.common.paths import RAW_SHARED_DIR, INTERIM_DIR
from sirps.common.schemas import save_dual


def build_shared_interim(cal_df: pd.DataFrame) -> dict:
    """Clean and align NIFTY 50, TRI, India VIX, sector indices, and T-bill rates."""
    cal_dates = cal_df[["date", "trading_day_index"]].copy()

    # 1. NIFTY 50 Price & TRI
    n50 = pd.read_csv(RAW_SHARED_DIR / "nifty50_price_daily.csv")
    tri = pd.read_csv(RAW_SHARED_DIR / "nifty50_tri_daily.csv")
    vix = pd.read_csv(RAW_SHARED_DIR / "india_vix_daily.csv")
    pe = pd.read_csv(RAW_SHARED_DIR / "nifty50_pe_pb_div_daily.csv")

    mkt = cal_dates.merge(
        n50[["date", "open", "high", "low", "close"]].rename(
            columns={"open": "nifty_open", "high": "nifty_high", "low": "nifty_low", "close": "nifty_close"}
        ),
        on="date",
        how="left",
    ).merge(
        tri[["date", "tri_close", "ntr_value"]].rename(columns={"tri_close": "nifty_tri_close"}),
        on="date",
        how="left",
    ).merge(
        vix[["date", "close"]].rename(columns={"close": "india_vix"}),
        on="date",
        how="left",
    ).merge(
        pe[["date", "pe", "pb", "div_yield"]],
        on="date",
        how="left",
    )

    # Track and forward-fill rare single-session VIX gap (e.g., 2024-03-02 Saturday DR session)
    mkt["vix_ffill_flag"] = mkt["india_vix"].isna()
    mkt["india_vix"] = mkt["india_vix"].ffill()

    # Align NIFTY Energy sector index for optional market features
    sec = pd.read_csv(RAW_SHARED_DIR / "sector_indices_daily.csv")
    sec_piv = sec.pivot(index="date", columns="index_name", values="close").reset_index()
    sec_piv.columns = [
        "date" if c == "date" else "sector_" + c.lower().replace(" ", "_") + "_close"
        for c in sec_piv.columns
    ]
    mkt = mkt.merge(sec_piv, on="date", how="left")

    # Align RBI 91-day T-bill yield: release date forward-filled onto trading calendar
    tb = pd.read_csv(RAW_SHARED_DIR / "rbi_91d_tbill_yield.csv")
    tb = tb[["auction_date", "implicit_yield_pct"]].rename(
        columns={"auction_date": "date", "implicit_yield_pct": "rbi_91d_tbill_pct"}
    )
    mkt["date_dt"] = pd.to_datetime(mkt["date"])
    tb["date_dt"] = pd.to_datetime(tb["date"])
    tb_sorted = tb.sort_values("date_dt")[["date_dt", "rbi_91d_tbill_pct"]]
    mkt = pd.merge_asof(
        mkt.sort_values("date_dt"),
        tb_sorted,
        on="date_dt",
        direction="backward",
    ).drop(columns=["date_dt"])
    mkt["rbi_91d_tbill_pct"] = mkt["rbi_91d_tbill_pct"].bfill()

    save_dual(mkt, INTERIM_DIR / "market_daily")
    return {"market_daily_rows": len(mkt), "vix_ffill_count": int(mkt["vix_ffill_flag"].sum())}
