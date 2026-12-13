"""Point-in-time TTM fundamental feature construction (Section 6.3 & Section 7)."""

import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR
from sirps.data.calendar import TradingCalendar


def compute_fundamental_features_pit(prices_df: pd.DataFrame, cal: TradingCalendar) -> pd.DataFrame:
    """Join point-in-time quarterly TTM and BS/CF fundamentals onto daily company rows."""
    q_all = pd.read_parquet(INTERIM_DIR / "fundamentals_quarterly_pit.parquet")
    a_all = pd.read_parquet(INTERIM_DIR / "fundamentals_annual_bs_cf_pit.parquet")

    out_frames = []
    for cid, pgrp in prices_df.groupby("company_id", sort=False):
        p_dates = pgrp[["company_id", "date", "market_cap_cr_pit", "close", "total_shares_pit"]].sort_values("date").reset_index(drop=True)
        q_sym = q_all[q_all["company_id"] == cid].sort_values("period_end").reset_index(drop=True).copy()
        a_sym = a_all[a_all["company_id"] == cid].sort_values("period_end").reset_index(drop=True).copy()

        # Precompute usable_from = available_date + 1 trading day (Section 7 core rule)
        q_sym["usable_from"] = q_sym["available_date"].apply(lambda d: cal.shift(d, 1) if pd.notna(d) else None)
        a_sym["usable_from"] = a_sym["available_date"].apply(lambda d: cal.shift(d, 1) if pd.notna(d) else None)

        q_sym = q_sym.dropna(subset=["usable_from"]).sort_values(["usable_from", "period_end"]).reset_index(drop=True)
        a_sym = a_sym.dropna(subset=["usable_from"]).sort_values(["usable_from", "period_end"]).reset_index(drop=True)

        # Evaluate strictly at each date t using only filings with usable_from <= t (O(N) monotonic pointer)
        q_dates = q_sym["usable_from"].tolist()
        a_dates = a_sym["usable_from"].tolist()
        qi = 0
        ai = 0
        n_q = len(q_dates)
        n_a = len(a_dates)

        feat_rows = []
        last_key = None
        cached_vals = None
        for t, mcap in zip(p_dates["date"].tolist(), p_dates["market_cap_cr_pit"].tolist()):
            while qi < n_q and q_dates[qi] <= t:
                qi += 1
            while ai < n_a and a_dates[ai] <= t:
                ai += 1

            cur_key = (qi, ai)
            if cur_key != last_key:
                q_avail = q_sym.iloc[:qi].sort_values("period_end") if qi > 0 else q_sym.iloc[:0]
                a_avail = a_sym.iloc[:ai].sort_values("period_end") if ai > 0 else a_sym.iloc[:0]

                ttm_rev = ttm_pat = ttm_int = ttm_pbt = ttm_eps = np.nan
                prev_ttm_rev = prev_ttm_eps = np.nan
                last_fin_avail = None

                if len(q_avail) >= 4:
                    last4 = q_avail.tail(4)
                    ttm_rev = last4["revenue_cr"].sum(min_count=4)
                    ttm_pat = last4["net_profit_cr"].sum(min_count=4)
                    ttm_int = last4["finance_costs_cr"].sum(min_count=1)
                    ttm_pbt = last4["pbt_cr"].sum(min_count=1)
                    ttm_eps = last4["eps_inr"].sum(min_count=4)
                    last_fin_avail = str(q_avail["available_date"].iloc[-1])
                    if len(q_avail) >= 8:
                        prev4 = q_avail.iloc[-8:-4]
                        prev_ttm_rev = prev4["revenue_cr"].sum(min_count=4)
                        prev_ttm_eps = prev4["eps_inr"].sum(min_count=4)
                    elif len(a_avail) >= 2:
                        prev_ttm_rev = a_avail["annual_revenue_cr"].iloc[-2]
                        prev_ttm_eps = a_avail["annual_eps_inr"].iloc[-2]
                elif len(a_avail) >= 1:
                    ann_only = a_avail[a_avail["period_type"] == "Annual"]
                    if not ann_only.empty:
                        ttm_rev = ann_only["annual_revenue_cr"].iloc[-1]
                        ttm_pat = ann_only["annual_net_profit_cr"].iloc[-1]
                        ttm_int = ann_only["annual_finance_costs_cr"].iloc[-1]
                        ttm_pbt = ann_only["annual_pbt_cr"].iloc[-1]
                        ttm_eps = ann_only["annual_eps_inr"].iloc[-1]
                        last_fin_avail = str(ann_only["available_date"].iloc[-1])
                        if len(ann_only) >= 2:
                            prev_ttm_rev = ann_only["annual_revenue_cr"].iloc[-2]
                            prev_ttm_eps = ann_only["annual_eps_inr"].iloc[-2]

                net_worth = debt = assets = ocf = np.nan
                if not a_avail.empty:
                    bs_row = a_avail.iloc[-1]
                    net_worth = bs_row["net_worth_cr"]
                    debt = bs_row["total_debt_cr"]
                    assets = bs_row["total_assets_cr"]
                    cf_rows = a_avail.dropna(subset=["ocf_cr"])
                    if not cf_rows.empty:
                        ocf = cf_rows["ocf_cr"].iloc[-1]
                    if last_fin_avail is None:
                        last_fin_avail = str(bs_row["available_date"])
                    else:
                        last_fin_avail = max(last_fin_avail, str(bs_row["available_date"]))

                rev_growth_yoy = ((ttm_rev / prev_ttm_rev) - 1.0) if (pd.notna(ttm_rev) and pd.notna(prev_ttm_rev) and prev_ttm_rev > 0) else np.nan
                eps_growth_yoy = ((ttm_eps - prev_ttm_eps) / abs(prev_ttm_eps)) if (pd.notna(ttm_eps) and pd.notna(prev_ttm_eps) and abs(prev_ttm_eps) > 0.01) else np.nan
                net_margin = (ttm_pat / ttm_rev) if (pd.notna(ttm_pat) and pd.notna(ttm_rev) and ttm_rev > 0) else np.nan
                roe = (ttm_pat / net_worth) if (pd.notna(ttm_pat) and pd.notna(net_worth) and net_worth > 0) else np.nan
                roa = (ttm_pat / assets) if (pd.notna(ttm_pat) and pd.notna(assets) and assets > 0) else np.nan
                debt_to_equity = (debt / net_worth) if (pd.notna(debt) and pd.notna(net_worth) and net_worth > 0) else np.nan
                interest_coverage = ((ttm_pbt + ttm_int) / ttm_int) if (pd.notna(ttm_pbt) and pd.notna(ttm_int) and ttm_int > 0) else np.nan
                ocf_to_assets = (ocf / assets) if (pd.notna(ocf) and pd.notna(assets) and assets > 0) else np.nan
                cached_vals = (ttm_pat, net_worth, last_fin_avail, rev_growth_yoy, eps_growth_yoy, net_margin, roe, roa, debt_to_equity, interest_coverage, ocf_to_assets)
                last_key = cur_key

            ttm_pat, net_worth, last_fin_avail, rev_growth_yoy, eps_growth_yoy, net_margin, roe, roa, debt_to_equity, interest_coverage, ocf_to_assets = cached_vals
            earnings_yield = (ttm_pat / mcap) if (pd.notna(ttm_pat) and pd.notna(mcap) and mcap > 0) else np.nan
            book_to_price = (net_worth / mcap) if (pd.notna(net_worth) and pd.notna(mcap) and mcap > 0) else np.nan
            log_market_cap = np.log(mcap) if (pd.notna(mcap) and mcap > 0) else np.nan
            days_since_filing = float((pd.Timestamp(t) - pd.Timestamp(last_fin_avail)).days) if last_fin_avail else np.nan

            feat_rows.append({
                "company_id": cid,
                "date": t,
                "fin_available_date": last_fin_avail,
                "rev_growth_yoy": rev_growth_yoy,
                "net_margin": net_margin,
                "roe": roe,
                "roa": roa,
                "debt_to_equity": debt_to_equity,
                "interest_coverage": interest_coverage,
                "eps_growth_yoy": eps_growth_yoy,
                "ocf_to_assets": ocf_to_assets,
                "earnings_yield": earnings_yield,
                "book_to_price": book_to_price,
                "log_market_cap": log_market_cap,
                "days_since_fin_filing": days_since_filing,
            })

        out_frames.append(pd.DataFrame(feat_rows))

    return pd.concat(out_frames, ignore_index=True)
