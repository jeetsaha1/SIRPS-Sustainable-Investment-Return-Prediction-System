"""Clean pilot daily stock prices, compute adjusted close, and verify quality."""

from datetime import datetime, timezone
import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, get_raw_company_dir
from sirps.common.schemas import save_dual, validate_columns


def _compute_adjusted_close(df_px: pd.DataFrame, df_ca: pd.DataFrame) -> pd.Series:
    """Compute backward total-return adjusted close from NSE raw close and corporate actions."""
    dates = df_px["date"].tolist()
    closes = df_px["close"].astype(float).tolist()
    yf_closes = df_px["yf_adj_close"].astype(float).tolist() if "yf_adj_close" in df_px.columns else [np.nan] * len(dates)
    factors = np.ones(len(df_px), dtype=float)

    ca_by_date = {}
    for _, r in df_ca.iterrows():
        ca_by_date.setdefault(r["ex_date"], []).append(r)

    for i in range(1, len(df_px)):
        d = dates[i]
        if d not in ca_by_date:
            continue
        prev_c = closes[i - 1]
        cur_c = closes[i]
        if prev_c <= 0 or np.isnan(prev_c):
            continue
        f_day = 1.0
        for act in ca_by_date[d]:
            if act["action_type"] == "DIVIDEND" and act["dividend_inr"] > 0:
                f_day *= max((prev_c - act["dividend_inr"]) / prev_c, 0.01)
            elif act["action_type"] == "SPLIT" and act["split_ratio"] > 0:
                f_day /= act["split_ratio"]
            elif act["action_type"] == "BONUS" and act.get("bonus_ratio", 0) > 0:
                f_day /= (1.0 + act["bonus_ratio"])
            elif act["action_type"] == "DEMERGER":
                y_prev, y_cur = yf_closes[i - 1], yf_closes[i]
                if pd.notna(y_prev) and pd.notna(y_cur) and y_cur > 0 and cur_c > 0:
                    f_day *= (y_prev / y_cur) * (cur_c / prev_c)
            elif act["action_type"] == "RIGHTS" and act["rights_held"] > 0 and prev_c > act["rights_price_inr"]:
                terp = (act["rights_held"] * prev_c + act["rights_new"] * act["rights_price_inr"]) / (
                    act["rights_held"] + act["rights_new"]
                )
                f_day *= terp / prev_c
        factors[i - 1] = f_day

    # Backward cumulative product: latest date factor = 1.0
    cum_adj = np.ones(len(df_px), dtype=float)
    for i in range(len(df_px) - 2, -1, -1):
        cum_adj[i] = cum_adj[i + 1] * factors[i]
    return pd.Series(closes * cum_adj, index=df_px.index)


def build_pilot_prices(symbols: list[str], cal_df: pd.DataFrame, ca_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean, adjust, and QA-check pilot company daily prices."""
    ingest_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cal_dates = cal_df[["date"]].copy()
    frames = []
    qa = {}

    for sym in symbols:
        sym_dir = get_raw_company_dir(sym)
        raw = pd.read_csv(sym_dir / "prices_daily_nse.csv")
        mcap = pd.read_csv(sym_dir / "market_cap_liquidity.csv")
        yf_full = pd.read_csv(sym_dir / "prices_daily_yahoo.csv")
        yf = yf_full[["date", "adj_close"]].rename(columns={"adj_close": "yf_adj_close"})

        first_dt = str(raw["date"].min())
        cal_sym = cal_dates[cal_dates["date"] >= first_dt].copy()
        df = cal_sym.merge(raw, on="date", how="left")
        df["company_id"] = sym
        for c in ["open", "high", "low", "close", "volume", "traded_value_inr"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        # Cross-fill missing NSE calendar days from Yahoo raw close/OHLC if available before short ffill
        df["price_ffill_flag"] = df["close"].isna()
        if df["price_ffill_flag"].any():
            yf_raw = yf_full.set_index("date")[["open", "high", "low", "close", "volume"]]
            miss_mask = df["close"].isna() & df["date"].isin(yf_raw.index)
            if miss_mask.any():
                for c in ["open", "high", "low", "close", "volume"]:
                    df.loc[miss_mask, c] = df.loc[miss_mask, "date"].map(yf_raw[c])
                tv_est = pd.to_numeric(df.loc[miss_mask, "close"], errors="coerce") * pd.to_numeric(df.loc[miss_mask, "volume"], errors="coerce")
                df.loc[miss_mask, "traded_value_inr"] = df.loc[miss_mask, "traded_value_inr"].fillna(tv_est)
            df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].ffill(limit=5)
            df["volume"] = df["volume"].fillna(0.0)
            df["traded_value_inr"] = df["traded_value_inr"].fillna(0.0)

        df = df.merge(yf, on="date", how="left")
        sym_ca = ca_df[ca_df["company_id"] == sym]
        df["adj_close"] = _compute_adjusted_close(df, sym_ca)
        df["adj_ret_1d"] = np.log(df["adj_close"] / df["adj_close"].shift(1))
        df["large_move_flag"] = df["adj_ret_1d"].abs() > 0.25

        df = df.merge(
            mcap[["date", "traded_value_cr", "rolling_252d_adtv_cr", "total_shares_pit", "market_cap_cr_pit"]],
            on="date",
            how="left",
        )

        # Cross-check cumulative adjusted return vs Yahoo Finance adjusted close
        valid_yf = df.dropna(subset=["yf_adj_close", "adj_close"])
        nse_cum = valid_yf["adj_close"].iloc[-1] / valid_yf["adj_close"].iloc[0]
        yf_cum = valid_yf["yf_adj_close"].iloc[-1] / valid_yf["yf_adj_close"].iloc[0]
        df["ingest_date"] = ingest_date

        qa[sym] = {
            "rows": int(len(df)),
            "missing_dates": int(df["price_ffill_flag"].sum()),
            "moves_over_25pct": int(df["large_move_flag"].sum()),
            "nse_cum_adj_factor": round(float(nse_cum), 4),
            "yf_cum_adj_factor": round(float(yf_cum), 4),
            "cum_factor_rel_diff_pct": round(abs(float(nse_cum - yf_cum)) / float(yf_cum) * 100.0, 2),
        }
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    validate_columns(out, "prices_daily")
    save_dual(out, INTERIM_DIR / "prices_daily")
    return out, qa
