"""Forward 63-trading-day target computation (Section 3 & Section 9)."""

import numpy as np
import pandas as pd


def compute_targets(prices_df: pd.DataFrame, mkt_df: pd.DataFrame, entry_lag: int = 1, exit_lag: int = 64) -> pd.DataFrame:
    """Compute y_excess and y_abs using entry close t+1 and exit close t+64."""
    mkt_sorted = mkt_df[["date", "nifty_tri_close"]].sort_values("date").reset_index(drop=True).copy()
    mkt_sorted["tri_entry"] = mkt_sorted["nifty_tri_close"].shift(-entry_lag)
    mkt_sorted["tri_exit"] = mkt_sorted["nifty_tri_close"].shift(-exit_lag)
    mkt_sorted["tri_log_ret_63d"] = np.log(mkt_sorted["tri_exit"] / mkt_sorted["tri_entry"])

    frames = []
    for cid, grp in prices_df.groupby("company_id", sort=False):
        df = grp[["company_id", "date", "adj_close"]].sort_values("date").reset_index(drop=True).copy()
        df["entry_date"] = df["date"].shift(-entry_lag)
        df["target_end_date"] = df["date"].shift(-exit_lag)
        df["p_entry"] = df["adj_close"].shift(-entry_lag)
        df["p_exit"] = df["adj_close"].shift(-exit_lag)
        df["y_abs"] = np.log(df["p_exit"] / df["p_entry"])
        df = df.merge(mkt_sorted[["date", "tri_log_ret_63d"]], on="date", how="left")
        df["y_excess"] = df["y_abs"] - df["tri_log_ret_63d"]
        frames.append(df[["company_id", "date", "entry_date", "target_end_date", "y_excess", "y_abs", "tri_log_ret_63d"]])

    return pd.concat(frames, ignore_index=True)
