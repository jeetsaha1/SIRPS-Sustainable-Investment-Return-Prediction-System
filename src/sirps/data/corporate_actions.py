"""Parse NSE corporate actions (dividends, splits, bonuses, rights)."""

import re
import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, get_raw_company_dir
from sirps.common.schemas import save_dual


def _parse_subject(subject: str, face_val: float) -> dict:
    s = str(subject or "")
    sl = s.lower()
    out = {
        "action_type": "OTHER",
        "dividend_inr": 0.0,
        "split_ratio": 1.0,
        "bonus_ratio": 0.0,
        "rights_new": 0.0,
        "rights_held": 0.0,
        "rights_price_inr": 0.0,
    }
    if "dividend" in sl or "div-" in sl or "div " in sl:
        m = re.search(r"(?:rs\.?|re\.?)\s*[-:]?\s*(\d+(?:\.\d+)?)", sl)
        if m:
            out["action_type"] = "DIVIDEND"
            out["dividend_inr"] = float(m.group(1))
    if "bonus" in sl:
        m_bon = re.search(r"bonus\s+(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", sl)
        if m_bon and float(m_bon.group(2)) > 0:
            out["action_type"] = "BONUS"
            out["bonus_ratio"] = float(m_bon.group(1)) / float(m_bon.group(2))
    if "rights" in sl:
        m_rat = re.search(r"rights\s+(\d+)\s*:\s*(\d+)", sl)
        m_prem = re.search(r"premium\s*(?:rs\.?|re\.?)?\s*(\d+(?:\.\d+)?)", sl)
        if m_rat:
            out["action_type"] = "RIGHTS"
            out["rights_new"] = float(m_rat.group(1))
            out["rights_held"] = float(m_rat.group(2))
            prem = float(m_prem.group(1)) if m_prem else 0.0
            out["rights_price_inr"] = prem + (face_val if pd.notna(face_val) else 1.0)
    if "demerger" in sl or "spin" in sl:
        out["action_type"] = "DEMERGER"
    if "split" in sl or "sub-division" in sl or "sub division" in sl:
        m_sp = re.findall(r"(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)", sl)
        if len(m_sp) >= 2 and float(m_sp[1]) > 0:
            out["action_type"] = "SPLIT"
            out["split_ratio"] = float(m_sp[0]) / float(m_sp[1])
    return out


def build_corporate_actions(symbols: list[str]) -> pd.DataFrame:
    """Parse NSE corporate actions and backfill pre-cutoff Yahoo dividends where NSE API caps history."""
    rows = []
    for sym in symbols:
        sym_dir = get_raw_company_dir(sym)
        ca_path = sym_dir / "corporate_actions.csv"
        sym_rows = []
        if ca_path.exists() and ca_path.stat().st_size >= 5:
            df = pd.read_csv(ca_path)
            if not df.empty and "exDate" in df.columns:
                for _, r in df.iterrows():
                    ex_dt = pd.to_datetime(r["exDate"], format="%d-%b-%Y", errors="coerce")
                    if pd.isna(ex_dt):
                        continue
                    fv = pd.to_numeric(r.get("faceVal"), errors="coerce")
                    parsed = _parse_subject(r.get("subject", ""), fv)
                    sym_rows.append({
                        "company_id": sym,
                        "ex_date": ex_dt.strftime("%Y-%m-%d"),
                        "subject": r.get("subject"),
                        "face_val": fv,
                        **parsed,
                        "source": "NSE_OFFICIAL",
                    })

        # Backfill older dividends missed when NSE /corporates-corporateActions caps at latest 20 rows
        yf_ca_path = sym_dir / "corporate_actions_yahoo.csv"
        if yf_ca_path.exists() and yf_ca_path.stat().st_size >= 5:
            yf_df = pd.read_csv(yf_ca_path)
            min_nse_dt = min([r["ex_date"] for r in sym_rows]) if sym_rows else "9999-12-31"
            existing_divs = [r["ex_date"] for r in sym_rows if r["action_type"] == "DIVIDEND"]
            for _, yr in yf_df.iterrows():
                if yr.get("action_type") != "DIVIDEND":
                    continue
                ydt = str(yr.get("ex_date", ""))
                amt = pd.to_numeric(yr.get("amount_or_ratio"), errors="coerce")
                if pd.isna(amt) or amt <= 0:
                    continue
                # Add if strictly earlier than oldest NSE CA row, or no NSE dividend within 4 days
                near_dup = any(abs((pd.Timestamp(ydt) - pd.Timestamp(d)).days) <= 4 for d in existing_divs)
                if (ydt < min_nse_dt or not sym_rows) and not near_dup:
                    sym_rows.append({
                        "company_id": sym,
                        "ex_date": ydt,
                        "subject": f"Yahoo Historical Dividend (INR {amt})",
                        "face_val": np.nan,
                        "action_type": "DIVIDEND",
                        "dividend_inr": float(amt),
                        "split_ratio": 1.0,
                        "bonus_ratio": 0.0,
                        "rights_new": 0.0,
                        "rights_held": 0.0,
                        "rights_price_inr": 0.0,
                        "source": "YAHOO_BACKFILL_PRE_NSE_CAP",
                    })
        rows.extend(sym_rows)

    cols = [
        "company_id", "ex_date", "subject", "face_val", "action_type",
        "dividend_inr", "split_ratio", "bonus_ratio", "rights_new", "rights_held", "rights_price_inr", "source"
    ]
    df_out = pd.DataFrame(rows, columns=cols).sort_values(["company_id", "ex_date"]).reset_index(drop=True) if rows else pd.DataFrame(columns=cols)
    save_dual(df_out, INTERIM_DIR / "corporate_actions")
    return df_out
