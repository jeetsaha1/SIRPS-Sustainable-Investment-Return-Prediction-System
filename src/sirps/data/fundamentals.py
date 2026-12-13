"""Point-in-time financial fundamentals builder (Section 6.3 & Section 7)."""

import re
import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, get_raw_company_dir
from sirps.common.schemas import save_dual
from sirps.data.calendar import TradingCalendar


def _to_float(val) -> float:
    if val is None or pd.isna(val):
        return np.nan
    s = str(val).replace(",", "").replace("%", "").strip()
    try:
        return float(s)
    except Exception:
        return np.nan


def _month_end_from_label(lbl: str) -> str | None:
    try:
        dt = pd.to_datetime(lbl, format="%b %Y")
        return (dt + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    except Exception:
        return None


def _match_filing_timestamp(period_end: str, nse_ann: pd.DataFrame, nse_fin_a: pd.DataFrame) -> str:
    """Match a period_end (YYYY-MM-DD) to its actual NSE board/filing broadcast timestamp."""
    pe_dt = pd.Timestamp(period_end)
    # 1. Check NSE annual/quarterly results table first
    for df in (nse_fin_a,):
        if "dt" in df.columns:
            sub = df[df["dt"] == pe_dt].sort_values("bdt_parsed")
            if not sub.empty and pd.notna(sub["broadCastDate"].iloc[0]):
                return str(sub["broadCastDate"].iloc[0])
    # 2. Check NSE result announcements within [period_end + 10d, period_end + 90d]
    cand = nse_ann[
        (nse_ann["an_dt_parsed"] >= pe_dt + pd.Timedelta(days=10))
        & (nse_ann["an_dt_parsed"] <= pe_dt + pd.Timedelta(days=95))
    ].sort_values("an_dt_parsed")
    if not cand.empty:
        return str(cand["an_dt"].iloc[0])
    # 3. Conservative SEBI LODR fallback (45d for Q1-Q3, 60d for Q4/Annual)
    lag = 60 if pe_dt.month == 3 else 45
    return (pe_dt + pd.Timedelta(days=lag)).strftime("%d-%b-%Y 18:00:00")


def _extract_screener_row(df: pd.DataFrame, prefix: str) -> dict:
    sub = df[df.iloc[:, 0].astype(str).str.lower().str.startswith(prefix.lower())]
    if sub.empty:
        return {}
    row = sub.iloc[0]
    return {col: _to_float(row[col]) for col in df.columns[1:]}


def _load_screener_csv(fin_dir, stem: str) -> tuple[pd.DataFrame, str]:
    """Load consolidated Screener table or fallback to standalone if consolidated absent."""
    p_cons = fin_dir / f"{stem}_consolidated.csv"
    p_stand = fin_dir / f"{stem}_standalone.csv"
    if p_cons.exists() and p_cons.stat().st_size > 20:
        df = pd.read_csv(p_cons)
        if not df.empty and len(df.columns) >= 2:
            return df, "Consolidated"
    if p_stand.exists() and p_stand.stat().st_size > 20:
        df = pd.read_csv(p_stand)
        if not df.empty and len(df.columns) >= 2:
            return df, "Standalone"
    return pd.DataFrame(), "Consolidated"


def build_fundamentals_pit(symbols: list[str], cal: TradingCalendar) -> dict:
    """Construct point-in-time quarterly P&L and annual BS/CF fundamentals (INR Crore)."""
    q_frames = []
    a_frames = []

    for sym in symbols:
        fin_dir = get_raw_company_dir(sym) / "financial_filings"
        xbrl_path = fin_dir / "xbrl_fundamentals_extracted.csv"
        xbrl = pd.read_csv(xbrl_path) if (xbrl_path.exists() and xbrl_path.stat().st_size > 10) else pd.DataFrame()
        ann_path = fin_dir / "nse_financial_result_announcements.csv"
        nse_ann = pd.read_csv(ann_path) if (ann_path.exists() and ann_path.stat().st_size > 10) else pd.DataFrame(columns=["an_dt"])
        nse_ann["an_dt_parsed"] = pd.to_datetime(nse_ann.get("an_dt"), format="%d-%b-%Y %H:%M:%S", errors="coerce")

        fina_path = fin_dir / "nse_financial_results_annual.csv"
        nse_fin_a = pd.read_csv(fina_path) if (fina_path.exists() and fina_path.stat().st_size > 10) else pd.DataFrame()
        if not nse_fin_a.empty and "toDate" in nse_fin_a.columns:
            nse_fin_a["dt"] = pd.to_datetime(nse_fin_a["toDate"], format="%d-%b-%Y", errors="coerce")
            nse_fin_a["bdt_parsed"] = pd.to_datetime(nse_fin_a.get("broadCastDate"), format="%d-%b-%Y %H:%M:%S", errors="coerce")
        else:
            nse_fin_a = pd.DataFrame(columns=["dt", "broadCastDate", "bdt_parsed"])

        # 1. Quarterly XBRLs (prefer Consolidated, fallback Standalone if Consolidated absent), first-reported
        q_rows = []
        if not xbrl.empty and "period_type" in xbrl.columns:
            xq = xbrl[xbrl["period_type"] == "Quarterly"].copy()
            if (xq["basis"] == "Consolidated").any():
                xq = xq[xq["basis"] == "Consolidated"].copy()
            xq["bdt_parsed"] = pd.to_datetime(xq["filed_timestamp"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
            xq = xq.sort_values("bdt_parsed").drop_duplicates(subset=["period_end"], keep="first")
            for _, r in xq.iterrows():
                avail = cal.next_trading_day(r["filed_timestamp"], buffer_days=1)
                q_rows.append({
                    "company_id": sym,
                    "period_end": r["period_end"],
                    "period_type": "Quarterly",
                    "basis": str(r.get("basis") or "Consolidated"),
                    "revenue_cr": r["revenue_inr"] / 1e7 if pd.notna(r["revenue_inr"]) else np.nan,
                    "finance_costs_cr": r["finance_costs_inr"] / 1e7 if pd.notna(r["finance_costs_inr"]) else np.nan,
                    "pbt_cr": r["pbt_inr"] / 1e7 if pd.notna(r["pbt_inr"]) else np.nan,
                    "net_profit_cr": r["net_profit_inr"] / 1e7 if pd.notna(r["net_profit_inr"]) else np.nan,
                    "eps_inr": r["eps_inr"],
                    "filed_timestamp": r["filed_timestamp"],
                    "available_date": avail,
                    "source": "NSE_XBRL",
                })

        # 2. Screener quarterly table for recent/missing quarters (matched to NSE filing timestamps)
        sc_q, q_basis = _load_screener_csv(fin_dir, "screener_quarterly")
        if not sc_q.empty:
            sc_rev = _extract_screener_row(sc_q, "Sales") or _extract_screener_row(sc_q, "Revenue")
            sc_int = _extract_screener_row(sc_q, "Interest")
            sc_pbt = _extract_screener_row(sc_q, "Profit before tax")
            sc_pat = _extract_screener_row(sc_q, "Net Profit")
            sc_eps = _extract_screener_row(sc_q, "EPS")
            sc_opm = _extract_screener_row(sc_q, "Operating Profit")

            existing_pe = {r["period_end"] for r in q_rows}
            for col in sc_q.columns[1:]:
                pe = _month_end_from_label(col)
                if pe and pe not in existing_pe:
                    fts = _match_filing_timestamp(pe, nse_ann, nse_fin_a)
                    avail = cal.next_trading_day(fts, buffer_days=1)
                    q_rows.append({
                        "company_id": sym,
                        "period_end": pe,
                        "period_type": "Quarterly",
                        "basis": q_basis,
                        "revenue_cr": sc_rev.get(col, np.nan),
                        "finance_costs_cr": sc_int.get(col, np.nan),
                        "pbt_cr": sc_pbt.get(col, np.nan),
                        "net_profit_cr": sc_pat.get(col, np.nan),
                        "eps_inr": sc_eps.get(col, np.nan),
                        "operating_profit_cr": sc_opm.get(col, np.nan),
                        "filed_timestamp": fts,
                        "available_date": avail,
                        "source": "SCREENER_PLUS_NSE_FILING_TS",
                    })

        if q_rows:
            df_q_sym = pd.DataFrame(q_rows).sort_values("period_end").reset_index(drop=True)
            q_frames.append(df_q_sym)

        # 3. Annual P&L, Balance Sheet & Cash Flow for BS/CF & early TTM fallback
        sc_pl, a_basis = _load_screener_csv(fin_dir, "screener_annual_pl")
        sc_bs, _ = _load_screener_csv(fin_dir, "screener_balance_sheet")
        sc_cf, _ = _load_screener_csv(fin_dir, "screener_cash_flow")
        if not sc_bs.empty and not sc_pl.empty:
            pl_rev = _extract_screener_row(sc_pl, "Sales") or _extract_screener_row(sc_pl, "Revenue")
            pl_int = _extract_screener_row(sc_pl, "Interest")
            pl_pbt = _extract_screener_row(sc_pl, "Profit before tax")
            pl_pat = _extract_screener_row(sc_pl, "Net Profit")
            pl_eps = _extract_screener_row(sc_pl, "EPS")

            bs_eq = _extract_screener_row(sc_bs, "Equity Capital") or _extract_screener_row(sc_bs, "Share Capital")
            bs_res = _extract_screener_row(sc_bs, "Reserves")
            bs_debt = _extract_screener_row(sc_bs, "Borrowings")
            bs_assets = _extract_screener_row(sc_bs, "Total Assets")
            cf_ocf = _extract_screener_row(sc_cf, "Cash from Operating Activity") if not sc_cf.empty else {}

            a_cols = [c for c in sc_bs.columns[1:] if _month_end_from_label(c) is not None]
            for col in a_cols:
                pe = _month_end_from_label(col)
                fts = _match_filing_timestamp(pe, nse_ann, nse_fin_a)
                avail = cal.next_trading_day(fts, buffer_days=1)
                eq_val = bs_eq.get(col, np.nan)
                res_val = bs_res.get(col, np.nan)
                net_worth = (eq_val + res_val) if (pd.notna(eq_val) and pd.notna(res_val)) else np.nan
                a_frames.append({
                    "company_id": sym,
                    "period_end": pe,
                    "period_type": "HalfYearly" if pe.endswith("-09-30") else "Annual",
                    "basis": a_basis,
                    "annual_revenue_cr": pl_rev.get(col, np.nan),
                    "annual_finance_costs_cr": pl_int.get(col, np.nan),
                    "annual_pbt_cr": pl_pbt.get(col, np.nan),
                    "annual_net_profit_cr": pl_pat.get(col, np.nan),
                    "annual_eps_inr": pl_eps.get(col, np.nan),
                    "net_worth_cr": net_worth,
                    "total_debt_cr": bs_debt.get(col, np.nan),
                    "total_assets_cr": bs_assets.get(col, np.nan),
                    "ocf_cr": cf_ocf.get(col, np.nan),
                    "filed_timestamp": fts,
                    "available_date": avail,
                    "source": "SCREENER_PLUS_NSE_TS",
                })

    df_q_all = pd.concat(q_frames, ignore_index=True)
    df_a_all = pd.DataFrame(a_frames).sort_values(["company_id", "period_end"]).reset_index(drop=True)
    save_dual(df_q_all, INTERIM_DIR / "fundamentals_quarterly_pit")
    save_dual(df_a_all, INTERIM_DIR / "fundamentals_annual_bs_cf_pit")
    return {
        "quarterly_rows": len(df_q_all),
        "annual_bs_cf_rows": len(df_a_all),
    }
