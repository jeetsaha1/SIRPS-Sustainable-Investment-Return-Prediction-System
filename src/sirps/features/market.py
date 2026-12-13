"""Market and sector features computed strictly causally up to date t (Section 9)."""

import numpy as np
import pandas as pd


def compute_market_features(mkt_df: pd.DataFrame, regime_df: pd.DataFrame) -> pd.DataFrame:
    """Compute NIFTY, VIX, sector return, and confirmed regime features."""
    df = mkt_df.sort_values("date").reset_index(drop=True).copy()
    nc = df["nifty_close"].astype(float)
    nr1 = np.log(nc / nc.shift(1))

    df["nifty_ret_21d"] = np.log(nc / nc.shift(21))
    df["nifty_ret_63d"] = np.log(nc / nc.shift(63))
    df["nifty_vol_21d"] = nr1.rolling(21, min_periods=21).std() * np.sqrt(252.0)
    df["india_vix_chg_21d"] = df["india_vix"] - df["india_vix"].shift(21)

    if "sector_nifty_energy_close" in df.columns:
        se = df["sector_nifty_energy_close"].astype(float)
        df["sector_energy_ret_21d"] = np.log(se / se.shift(21))
        df["sector_energy_ret_63d"] = np.log(se / se.shift(63))
    else:
        df["sector_energy_ret_21d"] = np.nan
        df["sector_energy_ret_63d"] = np.nan

    reg_cols = regime_df[["date", "drawdown_252", "confirmed_regime", "regime_code"]].rename(
        columns={
            "drawdown_252": "nifty_drawdown_252d",
            "confirmed_regime": "regime",
            "regime_code": "confirmed_regime_code",
        }
    )
    df = df.merge(reg_cols, on="date", how="left")
    keep = [
        "date", "nifty_ret_21d", "nifty_ret_63d", "nifty_vol_21d",
        "india_vix", "india_vix_chg_21d", "nifty_drawdown_252d",
        "regime", "confirmed_regime_code",
        "sector_energy_ret_21d", "sector_energy_ret_63d",
    ]
    return df[keep]
