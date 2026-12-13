"""Point-in-time BRSR / ESG feature join (Section 6.2, Section 9, Section 10)."""

import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, CONFIG_DIR
from sirps.data.calendar import TradingCalendar


def compute_esg_features_pit(prices_df: pd.DataFrame, cal: TradingCalendar) -> pd.DataFrame:
    """Join point-in-time ESG facts without ever zero-filling missing values."""
    esg = pd.read_parquet(INTERIM_DIR / "esg_facts.parquet")
    ind_cfg = pd.read_csv(CONFIG_DIR / "esg_indicators.csv")
    indicators = ind_cfg["indicator_id"].tolist()

    # Pivot by (company_id, fiscal_year, available_date)
    esg["usable_from"] = esg["available_date"].apply(lambda d: cal.shift(d, 1) if pd.notna(d) else None)

    out_frames = []
    for cid, pgrp in prices_df.groupby("company_id", sort=False):
        p_dates = pgrp[["company_id", "date"]].sort_values("date").reset_index(drop=True)
        e_sym = esg[esg["company_id"] == cid].dropna(subset=["usable_from"]).copy()

        # Group by fiscal_year
        snapshots = []
        for fy, fgrp in e_sym.groupby("fiscal_year"):
            avail_dt = str(fgrp["available_date"].max())
            usable_dt = str(fgrp["usable_from"].max())
            rec = {
                "fiscal_year": fy,
                "esg_available_date": avail_dt,
                "esg_usable_from": usable_dt,
            }
            val_map = fgrp.set_index("indicator_id")["value"].to_dict()
            present = 0
            for ind in indicators:
                v = val_map.get(ind, np.nan)
                rec[ind] = v
                rec[f"{ind}_missing"] = int(pd.isna(v))
                if pd.notna(v):
                    present += 1
            rec["esg_coverage_ratio"] = present / len(indicators)
            rec["esg_missing_count"] = len(indicators) - present
            snapshots.append(rec)

        snap_df = pd.DataFrame(snapshots).sort_values("esg_usable_from").reset_index(drop=True) if snapshots else pd.DataFrame()
        s_dates = snap_df["esg_usable_from"].tolist() if not snap_df.empty else []
        si = 0
        n_s = len(s_dates)

        rows = []
        for t in p_dates["date"].tolist():
            while si < n_s and s_dates[si] <= t:
                si += 1
            avail_snaps = snap_df.iloc[:si] if si > 0 else snap_df.iloc[:0]

            row_dict = {"company_id": cid, "date": t}
            if not avail_snaps.empty:
                latest = avail_snaps.iloc[-1]
                row_dict["has_esg"] = bool(latest["esg_coverage_ratio"] >= 0.60)
                row_dict["esg_available_date"] = latest["esg_available_date"]
                row_dict["esg_fiscal_year"] = latest["fiscal_year"]
                row_dict["esg_coverage_ratio"] = float(latest["esg_coverage_ratio"])
                row_dict["esg_missing_count"] = int(latest["esg_missing_count"])
                for ind in indicators:
                    row_dict[ind] = latest[ind]
                    row_dict[f"{ind}_missing"] = int(latest[f"{ind}_missing"])
            else:
                row_dict["has_esg"] = False
                row_dict["esg_available_date"] = None
                row_dict["esg_fiscal_year"] = None
                row_dict["esg_coverage_ratio"] = 0.0
                row_dict["esg_missing_count"] = len(indicators)
                for ind in indicators:
                    row_dict[ind] = np.nan
                    row_dict[f"{ind}_missing"] = 1
            rows.append(row_dict)

        out_frames.append(pd.DataFrame(rows))

    return pd.concat(out_frames, ignore_index=True)
