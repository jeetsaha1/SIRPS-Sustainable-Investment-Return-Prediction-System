"""Technical features computed strictly from causal history up to date t (Section 9)."""

import numpy as np
import pandas as pd


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_technical_features(prices_df: pd.DataFrame, mkt_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 13 blueprint technical features per company."""
    mkt_ret = np.log(mkt_df.set_index("date")["nifty_close"] / mkt_df.set_index("date")["nifty_close"].shift(1))
    mkt_ret.name = "mkt_ret_1d"

    frames = []
    for cid, grp in prices_df.groupby("company_id", sort=False):
        df = grp.sort_values("date").reset_index(drop=True).copy()
        p = df["adj_close"].astype(float)
        r1 = np.log(p / p.shift(1))

        df["ret_5d"] = np.log(p / p.shift(5))
        df["ret_21d"] = np.log(p / p.shift(21))
        df["ret_63d"] = np.log(p / p.shift(63))
        df["ret_126d"] = np.log(p / p.shift(126))
        # 12-1 month momentum: 252-day log return skipping latest 21 trading days
        df["mom_12_1"] = np.log(p.shift(21) / p.shift(252))

        ma50 = p.rolling(50, min_periods=50).mean()
        ma200 = p.rolling(200, min_periods=200).mean()
        df["price_to_ma50"] = (p / ma50) - 1.0
        df["price_to_ma200"] = (p / ma200) - 1.0

        df["vol_63d"] = r1.rolling(63, min_periods=63).std() * np.sqrt(252.0)

        # 126-day rolling beta vs NIFTY 50
        df["stock_ret_1d"] = r1
        df = df.merge(mkt_ret, on="date", how="left")
        cov = df["stock_ret_1d"].rolling(126, min_periods=126).cov(df["mkt_ret_1d"])
        var = df["mkt_ret_1d"].rolling(126, min_periods=126).var()
        df["beta_126d"] = cov / var.replace(0.0, np.nan)

        df["rsi_14"] = _compute_rsi(p, window=14)
        vol = df["volume"].astype(float)
        df["vol_ratio_21_126"] = vol.rolling(21, min_periods=21).mean() / vol.rolling(126, min_periods=126).mean().replace(0.0, np.nan)

        roll_peak_126 = p.rolling(126, min_periods=126).max()
        df["max_drawdown_126d"] = (p / roll_peak_126) - 1.0
        df["log_traded_value"] = np.log1p(df["traded_value_inr"].clip(lower=0.0))

        df = df.drop(columns=["stock_ret_1d", "mkt_ret_1d"])
        frames.append(df)

    return pd.concat(frames, ignore_index=True)
