"""Point-in-time BRSR / ESG fact extraction and standardization (Section 6.1 & 6.2)."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, get_raw_company_dir
from sirps.common.schemas import save_dual, validate_columns
from sirps.data.calendar import TradingCalendar


def _fy_from_dates(sd: str | None, ed: str | None) -> str | None:
    if not sd or not ed or len(sd) < 10 or len(ed) < 10:
        return None
    if sd[4:] == "-04-01" and ed[4:] == "-03-31":
        try:
            y0 = int(sd[:4])
            y1 = int(ed[:4])
            if y1 == y0 + 1 and 2020 <= y0 <= 2027:
                return f"FY{y0}-{str(y1)[-2:]}"
        except Exception:
            return None
    return None


def _parse_brsr_xml_all_fys(esg_dir: Path) -> tuple[dict, dict]:
    """Extract raw BRSR XBRL values across all available fiscal years from all XML files."""
    by_fy: dict[str, dict] = {}
    xml_src: dict[str, str] = {}
    xml_files = sorted(esg_dir.glob("*BRSR*.xml"))

    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            continue
        ctxs = {}
        for el in root.iter():
            if el.tag.split("}")[-1] == "context":
                sd, ed = None, None
                members = set()
                for ch in el.iter():
                    t = ch.tag.split("}")[-1]
                    if t == "startDate" and ch.text:
                        sd = ch.text.strip()
                    elif t == "endDate" and ch.text:
                        ed = ch.text.strip()
                    elif t == "explicitMember" and ch.text:
                        members.add(ch.text.split(":")[-1])
                ctxs[el.get("id")] = (sd, ed, members)

        # Direct year of this XML file (if encoded in filename e.g. FY2025_2026)
        m_yr = re.search(r"FY(\d{4})_(\d{4})", xml_path.name)
        file_cy = f"FY{m_yr.group(1)}-{m_yr.group(2)[-2:]}" if m_yr else None

        parsed_file: dict[str, dict] = {}
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if el.text is None or not el.text.strip():
                continue
            sd, ed, members = ctxs.get(el.get("contextRef", ""), (None, None, set()))
            fy = _fy_from_dates(sd, ed)
            if not fy:
                continue
            try:
                val = float(el.text.strip())
            except Exception:
                continue

            d_fy = parsed_file.setdefault(fy, {})
            unit = el.get("unitRef", "")
            if not members:
                d_fy[tag] = (val, unit)
            elif tag == "LostTimeInjuryFrequencyRatePerOneMillionPersonHoursWorked" and "EmployeesMember" in members:
                d_fy["LTIFR_Employees"] = (val, unit)
            elif (
                tag == "PercentageOfEmployeesOrWorkersIncludingDifferentlyAbled"
                and "FemaleMember" in members
                and "EmployeesMember" in members
            ):
                d_fy["Female_Employees_Frac"] = (val, unit)

        for fy, d_vals in parsed_file.items():
            # Prefer direct current-year XML over comparative PY data if both exist
            is_direct = (file_cy == fy)
            if fy not in by_fy or is_direct:
                by_fy[fy] = d_vals
                xml_src[fy] = xml_path.name if is_direct else f"{xml_path.name} (comparative)"

    return by_fy, xml_src


def _get_brsr_filing_dates(sym: str) -> dict:
    """Resolve actual NSE filing timestamps across FY2021-22..FY2025-26 BRSR/AR filings."""
    comp_dir = get_raw_company_dir(sym)
    esg_dir = comp_dir / "esg_brsr_reports"
    fin_dir = comp_dir / "financial_filings"

    dates = {}
    brsr_idx_path = esg_dir / "nse_brsr_filings_index.csv"
    if brsr_idx_path.exists() and brsr_idx_path.stat().st_size > 10:
        brsr_idx = pd.read_csv(brsr_idx_path)
        for _, r in brsr_idx.iterrows():
            fy_f = r.get("fyFrom")
            fy_t = r.get("fyTo")
            sub_dt = pd.to_datetime(r.get("submissionDate"), format="%d-%b-%Y", errors="coerce")
            if pd.notna(fy_f) and pd.notna(fy_t) and pd.notna(sub_dt):
                fy_lbl = f"FY{int(fy_f)}-{str(int(fy_t))[-2:]}"
                xname = str(r.get("xbrlFile", "") or "").split("/")[-1] or f"{sym}_BRSR_{fy_lbl}.xml"
                dates[fy_lbl] = (sub_dt.strftime("%Y-%m-%d"), xname)

    ann_path = fin_dir / "nse_corporate_announcements_all.csv"
    ann = pd.read_csv(ann_path) if (ann_path.exists() and ann_path.stat().st_size > 10) else pd.DataFrame()
    if not ann.empty and "an_dt" in ann.columns:
        ann["an_dt_parsed"] = pd.to_datetime(ann["an_dt"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
        br_mask = (
            ann["desc"].astype(str).str.contains("BRSR|Business Responsibility|Sustainab", case=False, na=False)
            | ann.get("attchmntFile", pd.Series("", index=ann.index)).astype(str).str.contains("BRSR", case=False, na=False)
        )
        for yr in range(2021, 2026):
            fy_lbl = f"FY{yr}-{str(yr+1)[-2:]}"
            if fy_lbl in dates:
                continue
            sub = ann[
                br_mask
                & (ann["an_dt_parsed"] >= f"{yr+1}-04-01")
                & (ann["an_dt_parsed"] <= f"{yr+1}-10-15")
            ].sort_values("an_dt_parsed")
            if not sub.empty:
                dates[fy_lbl] = (
                    sub["an_dt_parsed"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
                    str(sub["attchmntFile"].iloc[0]).split("/")[-1],
                )

    ar_path = esg_dir / "nse_annual_reports_index.csv"
    if ar_path.exists() and ar_path.stat().st_size > 10:
        ar = pd.read_csv(ar_path)
        for yr in range(2021, 2026):
            fy_lbl = f"FY{yr}-{str(yr+1)[-2:]}"
            if fy_lbl in dates or "fromYr" not in ar.columns:
                continue
            ar_y = ar[(ar["fromYr"] == yr) & (ar["toYr"] == yr + 1)]
            if not ar_y.empty:
                row0 = ar_y.iloc[0]
                dt_raw = row0.get("broadcast_dttm")
                if not dt_raw or str(dt_raw).strip() == "-":
                    dt_raw = row0.get("disseminationDateTime")
                dt_p = pd.to_datetime(dt_raw, format="%d-%b-%Y %H:%M:%S", errors="coerce")
                fname = str(row0.get("fileName", "")).split("/")[-1]
                if pd.isna(dt_p):
                    m_dt = re.search(r"_(\d{2})(\d{2})(20\d{2})\d{0,6}", fname)
                    if m_dt:
                        dt_p = pd.to_datetime(f"{m_dt.group(3)}-{m_dt.group(2)}-{m_dt.group(1)}", errors="coerce")
                if pd.notna(dt_p):
                    dates[fy_lbl] = (dt_p.strftime("%Y-%m-%d %H:%M:%S"), fname)
    return dates


_HISTORICAL_BRSR_DOCS = {
    ("TATAPOWER", "FY2021-22"): {
        "filed_timestamp": "2022-06-13 10:25:41",
        "source_doc": "TATAPOWER_AnnualReport_FY2021_2022.zip::AR_20052_TATAPOWER_2021_2022_13062022102541.pdf",
        "facts": {
            "esg_renewable_share": (np.nan, "", "fraction", "NR", "PDF_P6_E1_p212"),
            "esg_energy_intensity": (6531.20, "GJ/INR_cr", "GJ_per_INR_cr", "VALUE", "PDF_P6_E1_p212"),
            "esg_emissions_intensity": (648.6, "tCO2e/INR", "tCO2e_per_INR_cr", "VALUE", "PDF_P6_E6_p213"),
            "esg_water_intensity": (1500.0, "L/INR", "kL_per_INR_cr", "VALUE", "PDF_P6_E3_p212"),
            "esg_waste_recovery_rate": (5286315.0 / 6051993.0, "MT/MT", "fraction", "VALUE", "PDF_P6_E8_p214"),
            "esg_ltifr": (0.0, "per_1M_hrs", "per_million_hrs", "VALUE", "PDF_P3_E11_p208"),
            "esg_women_workforce_pct": (1752.0 / 21636.0 * 100.0, "headcount/headcount", "pct", "VALUE", "PDF_S1_Q18_p200"),
        },
    },
    ("TATAPOWER", "FY2022-23"): {
        "filed_timestamp": "2023-05-27 15:12:16",
        "source_doc": "TATAPOWER_AnnBRSR_2023-05-27_TATAPOWER_27052023151216_BRSRsigned.pdf",
        "facts": {
            "esg_renewable_share": (np.nan, "", "fraction", "NR", "PDF_P6_E1_p25"),
            "esg_energy_intensity": (7298.34, "GJ/INR_cr", "GJ_per_INR_cr", "VALUE", "PDF_P6_E1_p25"),
            "esg_emissions_intensity": (513.7, "tCO2e/INR", "tCO2e_per_INR_cr", "VALUE", "PDF_P6_E7_p26"),
            "esg_water_intensity": (1200.0, "L/INR", "kL_per_INR_cr", "VALUE", "PDF_P6_E3_p25"),
            "esg_waste_recovery_rate": (5963730.0 / 5963730.0, "MT/MT", "fraction", "VALUE", "PDF_P6_E9_p26"),
            "esg_ltifr": (0.0, "per_1M_hrs", "per_million_hrs", "VALUE", "PDF_P3_E11_p18"),
            "esg_women_workforce_pct": (2034.0 / 23025.0 * 100.0, "headcount/headcount", "pct", "VALUE", "PDF_S1_Q18_p4"),
        },
    },
    ("TATAPOWER", "FY2023-24"): {
        "filed_timestamp": "2024-06-21 19:48:40",
        "source_doc": "TATAPOWER_AnnualReport_FY2023_2024.pdf",
        "facts": {
            "esg_renewable_share": (163728.0 / 505440434.0, "GJ/GJ", "fraction", "VALUE", "PDF_P6_E1_p273"),
            "esg_energy_intensity": (8210.0, "GJ/INR", "GJ_per_INR_cr", "VALUE", "PDF_P6_E1_p273"),
            "esg_emissions_intensity": (675.0, "tCO2e/INR", "tCO2e_per_INR_cr", "VALUE", "PDF_P6_E7_p276"),
            "esg_water_intensity": (5200.0, "kL/INR", "kL_per_INR_cr", "VALUE", "PDF_P6_E3_p274"),
            "esg_waste_recovery_rate": (3791.0 / 6733693.0, "MT/MT", "fraction", "VALUE", "PDF_P6_E9_p276-277"),
            "esg_ltifr": (0.06, "per_1M_hrs", "per_million_hrs", "VALUE", "PDF_P3_E11_p264"),
            "esg_women_workforce_pct": (2294.0 / 23652.0 * 100.0, "headcount/headcount", "pct", "VALUE", "PDF_S1_Q20_p249"),
        },
    },
    ("JSWENERGY", "FY2021-22"): {
        "filed_timestamp": "2022-06-01 12:04:54",
        "source_doc": "JSWENERGY_AnnBRSR_2022-06-01_JSWENERGY_01062022120453_BRSR.pdf",
        "facts": {
            "esg_renewable_share": (126000.0 / (126000.0 + 91911470.31), "GJ/GJ", "fraction", "VALUE", "PDF_P6_L1_p29"),
            "esg_energy_intensity": (10530.0, "GJ/INR", "GJ_per_INR_cr", "VALUE", "PDF_P6_E1_p25"),
            "esg_emissions_intensity": (1700.0, "tCO2e/INR", "tCO2e_per_INR_cr", "VALUE", "PDF_P6_E6_p27"),
            "esg_water_intensity": (2800.0, "kL/INR", "kL_per_INR_cr", "VALUE", "PDF_P6_E3_p26"),
            "esg_waste_recovery_rate": (1493616.77 / 1493616.77, "MT/MT", "fraction", "VALUE", "PDF_P6_E8_p28"),
            "esg_ltifr": (0.0, "per_1M_hrs", "per_million_hrs", "VALUE", "PDF_P3_E11_p17"),
            "esg_women_workforce_pct": (70.0 / 1603.0 * 100.0, "headcount/headcount", "pct", "VALUE", "PDF_S1_Q18_p2"),
        },
    },
    ("JSWENERGY", "FY2022-23"): {
        "filed_timestamp": "2023-06-08 23:09:28",
        "source_doc": "JSWENERGY_AnnBRSR_2023-06-08_JSWENERGY_08062023230928_LettertoSEforBRSR.pdf",
        "facts": {
            "esg_renewable_share": (124444.0 / 94424719.73, "GJ/GJ", "fraction", "VALUE", "PDF_P6_E1_p33"),
            "esg_energy_intensity": (8690.0, "GJ/INR", "GJ_per_INR_cr", "VALUE", "PDF_P6_E1_p30"),
            "esg_emissions_intensity": (1500.0, "tCO2e/INR", "tCO2e_per_INR_cr", "VALUE", "PDF_P6_E7_p31"),
            "esg_water_intensity": (2400.0, "kL/INR", "kL_per_INR_cr", "VALUE", "PDF_P6_E3_p31"),
            "esg_waste_recovery_rate": (1380407.0 / 1344567.10, "MT/MT", "fraction", "VALUE", "PDF_P6_E9_p32"),
            "esg_ltifr": (0.0, "per_1M_hrs", "per_million_hrs", "VALUE", "PDF_P3_E11_p21"),
            "esg_women_workforce_pct": (104.0 / 2310.0 * 100.0, "headcount/headcount", "pct", "VALUE", "PDF_S1_Q18_p3"),
        },
    },
    ("JSWENERGY", "FY2023-24"): {
        "filed_timestamp": "2024-06-12 22:39:30",
        "source_doc": "JSWENERGY_AnnBRSR_2024-06-12_JSWENERGY_12062024223930_LettertoBSENSEBRSR.pdf",
        "facts": {
            "esg_renewable_share": (179804.85 / 128093143.09, "GJ/GJ", "fraction", "VALUE", "PDF_P6_E1_p28"),
            "esg_energy_intensity": (10000.0, "GJ/INR", "GJ_per_INR_cr", "VALUE", "PDF_P6_E1_p28"),
            "esg_emissions_intensity": (1500.0, "tCO2e/INR", "tCO2e_per_INR_cr", "VALUE", "PDF_P6_E7_p30"),
            "esg_water_intensity": (2400.0, "kL/INR", "kL_per_INR_cr", "VALUE", "PDF_P6_E3_p29"),
            "esg_waste_recovery_rate": (1368403.62 / 1358748.42, "MT/MT", "fraction", "VALUE", "PDF_P6_E9_p31"),
            "esg_ltifr": (0.0, "per_1M_hrs", "per_million_hrs", "VALUE", "PDF_P3_E11_p20"),
            "esg_women_workforce_pct": (124.0 / 2500.0 * 100.0, "headcount/headcount", "pct", "VALUE", "PDF_S1_Q20_p3"),
        },
    },
}

# Board composition extracted from Annual Report Corporate Governance tables
_VERIFIED_INDEPENDENT_DIRECTORS = {
    ("TATAPOWER", "FY2021-22"): (5.0 / 10.0 * 100.0, "VALUE", "TATAPOWER_AnnualReport_FY2021_2022.zip::AR_20052_TATAPOWER_2021_2022_13062022102541.pdf", "AR_CG_Table2_p165-167", "2022-06-13 10:25:41"),
    ("TATAPOWER", "FY2022-23"): (5.0 / 10.0 * 100.0, "VALUE", "TATAPOWER_AnnualReport_FY2022_2023.zip::AR_2022_2023.pdf", "AR_CG_Table2_p204-205", "2023-05-27 14:52:27"),
    ("TATAPOWER", "FY2023-24"): (5.0 / 8.0 * 100.0, "VALUE", "TATAPOWER_AnnualReport_FY2023_2024.pdf", "AR_CG_Table2_p214-215", "2024-06-21 19:48:40"),
    ("TATAPOWER", "FY2024-25"): (np.nan, "NC", "TATAPOWER_AnnualReport_FY2024_2025.pdf", "AR_CG_TRUNCATED_UNREADABLE", "2025-06-10 23:31:30"),
    ("TATAPOWER", "FY2025-26"): (7.0 / 10.0 * 100.0, "VALUE", "TATAPOWER_AnnualReport_FY2025_2026.pdf", "AR_CG_Table2_p132", "2026-06-10 20:35:10"),
    ("JSWENERGY", "FY2021-22"): (5.0 / 8.0 * 100.0, "VALUE", "JSWENERGY_AnnualReport_FY2021_2022.zip::AR_19945_JSWENERGY_2021_2022_23052022210959.pdf", "AR_CG_Table_p256", "2022-05-23 21:09:59"),
    ("JSWENERGY", "FY2022-23"): (5.0 / 9.0 * 100.0, "VALUE", "JSWENERGY_AnnualReport_FY2022_2023.zip::AR_21991_JSWENERGY_2022_2023_08062023223912.pdf", "AR_CG_Board_p223", "2023-06-08 22:39:12"),
    ("JSWENERGY", "FY2023-24"): (6.0 / 11.0 * 100.0, "VALUE", "JSWENERGY_AnnualReport_FY2023_2024.pdf", "AR_CG_Board_p282", "2024-06-12 22:36:42"),
    ("JSWENERGY", "FY2024-25"): (7.0 / 12.0 * 100.0, "VALUE", "JSWENERGY_AnnualReport_FY2024_2025.pdf", "AR_CG_Board_p372-375", "2025-06-19 00:03:07"),
    ("JSWENERGY", "FY2025-26"): (7.0 / 10.0 * 100.0, "VALUE", "JSWENERGY_AnnualReport_FY2025_2026.pdf", "AR_CG_Board_p85-86", "2026-06-16 23:52:43"),
}


# FY2024-25 standalone BRSR PDF Q20 Women in workforce (%) (omitted from FY25-26 XBRL comparative context)
_FY25_PDF_WOMEN_FALLBACK = {
    "TATAPOWER": (2431.0 / 23668.0 * 100.0, "TATAPOWER_AnnBRSR_2025-06-10_VPTPCL_10062025233557_BRSR.pdf", "PDF_S1_Q20_p4", "2025-06-10 23:36:21"),
    "JSWENERGY": (177.0 / 3129.0 * 100.0, "JSWENERGY_AnnBRSR_2025-06-19_RITESHJSWEL_19062025002753_BRSR.pdf", "PDF_S1_Q20_p3", "2025-06-19 00:27:53"),
}


def build_esg_facts(symbols: list[str], cal: TradingCalendar) -> pd.DataFrame:
    """Build point-in-time esg_facts table across all study companies (XBRL + verified PDF disclosures)."""
    rows = []

    pdf_extra_path = INTERIM_DIR / "universe_brsr_pdf_facts.csv"
    pdf_extra = {}
    if pdf_extra_path.exists() and pdf_extra_path.stat().st_size > 20:
        df_px_ext = pd.read_csv(pdf_extra_path)
        for _, pr in df_px_ext.iterrows():
            pdf_extra[(str(pr["company_id"]), str(pr["fiscal_year"]), str(pr["indicator_id"]))] = pr.to_dict()

    for sym in symbols:
        esg_dir = get_raw_company_dir(sym) / "esg_brsr_reports"
        by_fy, xml_src = _parse_brsr_xml_all_fys(esg_dir)
        filing_map = _get_brsr_filing_dates(sym)

        # Track (sym, fy, indicator_id) already emitted by audited historical dictionary
        emitted_keys = set()

        # 1. Audited historical BRSR PDF disclosures (pilot TATAPOWER & JSWENERGY FY21-22..FY23-24)
        for fy in ["FY2021-22", "FY2022-23", "FY2023-24"]:
            hist = _HISTORICAL_BRSR_DOCS.get((sym, fy))
            if not hist:
                continue
            filed_ts = hist["filed_timestamp"]
            avail = cal.next_trading_day(filed_ts, buffer_days=1)
            src_doc = hist["source_doc"]
            for ind_id, (val, u_raw, u_std, status, page) in hist["facts"].items():
                rows.append({
                    "company_id": sym,
                    "fiscal_year": fy,
                    "indicator_id": ind_id,
                    "value": float(val) if (val is not None and not pd.isna(val)) else np.nan,
                    "unit_raw": u_raw,
                    "unit_std": u_std,
                    "status": status,
                    "source_doc": src_doc,
                    "page": page,
                    "filed_timestamp": filed_ts,
                    "available_date": avail,
                    "restated_flag": False,
                    "entered_by": "PDF_VERIFIED_REVIEW",
                    "verified_by": "PILOT_PDF_AUDIT",
                })
                emitted_keys.add((sym, fy, ind_id))

            id_info = _VERIFIED_INDEPENDENT_DIRECTORS.get((sym, fy))
            if id_info:
                id_val, id_status, id_doc, id_page, id_ts = id_info
                rows.append({
                    "company_id": sym,
                    "fiscal_year": fy,
                    "indicator_id": "esg_independent_directors_pct",
                    "value": float(id_val) if (id_val is not None and not pd.isna(id_val)) else np.nan,
                    "unit_raw": "directors/directors" if id_status == "VALUE" else "",
                    "unit_std": "pct",
                    "status": id_status,
                    "source_doc": id_doc,
                    "page": id_page,
                    "filed_timestamp": id_ts,
                    "available_date": cal.next_trading_day(id_ts, buffer_days=1),
                    "restated_flag": False,
                    "entered_by": "PDF_VERIFIED_REVIEW",
                    "verified_by": "PILOT_PDF_AUDIT",
                })
                emitted_keys.add((sym, fy, "esg_independent_directors_pct"))

        # 2. XBRL BRSR disclosures across all FYs available for this company + verified CG/PDF fallbacks
        all_fys = sorted(set(by_fy.keys()) | {fy for (s, fy, _) in pdf_extra if s == sym})
        if sym in ("TATAPOWER", "JSWENERGY"):
            all_fys = sorted(set(all_fys) | {"FY2024-25", "FY2025-26"})

        for fy in all_fys:
            if (sym, fy) in _HISTORICAL_BRSR_DOCS:
                continue
            d = by_fy.get(fy, {})
            filed_ts, doc_ref = filing_map.get(fy, (None, f"{sym}_BRSR_{fy}.xml"))
            if not filed_ts:
                # If filing date missing from NSE announcements/index, cannot safely assign PIT date
                continue
            avail = cal.next_trading_day(filed_ts, buffer_days=1)
            raw_xml_name = xml_src.get(fy, f"{sym}_BRSR_{fy}.xml")
            src_doc = f"{raw_xml_name} (filed {doc_ref})" if ("comparative" in raw_xml_name and doc_ref) else raw_xml_name

            def add_fact(ind_id: str, val, u_raw: str, u_std: str, status: str, page: str) -> None:
                if (sym, fy, ind_id) in emitted_keys:
                    return
                if status != "VALUE" and (sym, fy, ind_id) in pdf_extra:
                    px = pdf_extra[(sym, fy, ind_id)]
                    p_ts = str(px.get("filed_timestamp") or filed_ts)
                    rows.append({
                        "company_id": sym,
                        "fiscal_year": fy,
                        "indicator_id": ind_id,
                        "value": float(px["value"]) if pd.notna(px["value"]) else np.nan,
                        "unit_raw": str(px.get("unit_raw") or u_raw),
                        "unit_std": u_std,
                        "status": str(px.get("status") or "VALUE"),
                        "source_doc": str(px.get("source_doc") or src_doc),
                        "page": str(px.get("page") or "PDF_EXTRACTED"),
                        "filed_timestamp": p_ts,
                        "available_date": cal.next_trading_day(p_ts, buffer_days=1),
                        "restated_flag": False,
                        "entered_by": "PDF_REGEX_EXTRACTOR",
                        "verified_by": "UNIVERSE_PDF_SCAN",
                    })
                    emitted_keys.add((sym, fy, ind_id))
                    return

                rows.append({
                    "company_id": sym,
                    "fiscal_year": fy,
                    "indicator_id": ind_id,
                    "value": float(val) if (val is not None and not pd.isna(val)) else np.nan,
                    "unit_raw": u_raw,
                    "unit_std": u_std,
                    "status": status,
                    "source_doc": src_doc,
                    "page": page,
                    "filed_timestamp": filed_ts,
                    "available_date": avail,
                    "restated_flag": False,
                    "entered_by": "XBRL_PARSER",
                    "verified_by": "PENDING_SECOND_REVIEWER",
                })
                emitted_keys.add((sym, fy, ind_id))

            # 1. Renewable energy share
            ren = d.get("TotalEnergyConsumedFromRenewableSources")
            tot_e = d.get("TotalEnergyConsumedFromRenewableAndNonRenewableSources")
            if ren and tot_e and tot_e[0] > 0:
                add_fact("esg_renewable_share", ren[0] / tot_e[0], f"{ren[1]}/{tot_e[1]}", "fraction", "VALUE", "XBRL_P6_E1")
            else:
                add_fact("esg_renewable_share", np.nan, "", "fraction", "NR", "XBRL_P6_E1")

            # 2. Energy intensity (convert per INR -> per INR Cr via * 1e7)
            ei = d.get("EnergyIntensityPerRupeeOfTurnover")
            if ei:
                add_fact("esg_energy_intensity", ei[0] * 1e7, ei[1], "GJ_per_INR_cr", "VALUE", "XBRL_P6_E1")
            else:
                add_fact("esg_energy_intensity", np.nan, "", "GJ_per_INR_cr", "NR", "XBRL_P6_E1")

            # 3. Emissions intensity (Scope 1 + 2 per INR Cr)
            emi = d.get("TotalScope1AndScope2EmissionsIntensityPerRupeeOfTurnover")
            if emi:
                add_fact("esg_emissions_intensity", emi[0] * 1e7, emi[1], "tCO2e_per_INR_cr", "VALUE", "XBRL_P6_E7")
            else:
                add_fact("esg_emissions_intensity", np.nan, "", "tCO2e_per_INR_cr", "NR", "XBRL_P6_E7")

            # 4. Water intensity (kL per INR Cr)
            wi = d.get("WaterIntensityPerRupeeOfTurnover")
            if wi:
                add_fact("esg_water_intensity", wi[0] * 1e7, wi[1], "kL_per_INR_cr", "VALUE", "XBRL_P6_E3")
            else:
                add_fact("esg_water_intensity", np.nan, "", "kL_per_INR_cr", "NR", "XBRL_P6_E3")

            # 5. Waste recovery rate
            wrec = d.get("TotalWasteRecovered")
            wgen = d.get("TotalWasteGenerated")
            if wrec and wgen and wgen[0] > 0:
                add_fact("esg_waste_recovery_rate", wrec[0] / wgen[0], f"{wrec[1]}/{wgen[1]}", "fraction", "VALUE", "XBRL_P6_E9")
            else:
                add_fact("esg_waste_recovery_rate", np.nan, "", "fraction", "NR", "XBRL_P6_E9")

            # 6. LTIFR (Employees)
            lt = d.get("LTIFR_Employees")
            if lt:
                add_fact("esg_ltifr", lt[0], lt[1], "per_million_hrs", "VALUE", "XBRL_P3_E11")
            else:
                add_fact("esg_ltifr", np.nan, "", "per_million_hrs", "NR", "XBRL_P3_E11")

            # 7. Women in workforce (%)
            fem = d.get("Female_Employees_Frac")
            if fem:
                pct_val = fem[0] * 100.0 if fem[0] <= 1.0 else fem[0]
                add_fact("esg_women_workforce_pct", pct_val, fem[1], "pct", "VALUE", "XBRL_S1_Q20")
            elif fy == "FY2024-25" and sym in _FY25_PDF_WOMEN_FALLBACK:
                w_val, w_doc, w_page, w_ts = _FY25_PDF_WOMEN_FALLBACK[sym]
                rows.append({
                    "company_id": sym,
                    "fiscal_year": fy,
                    "indicator_id": "esg_women_workforce_pct",
                    "value": float(w_val),
                    "unit_raw": "headcount/headcount",
                    "unit_std": "pct",
                    "status": "VALUE",
                    "source_doc": w_doc,
                    "page": w_page,
                    "filed_timestamp": w_ts,
                    "available_date": cal.next_trading_day(w_ts, buffer_days=1),
                    "restated_flag": False,
                    "entered_by": "PDF_VERIFIED_REVIEW",
                    "verified_by": "PILOT_PDF_AUDIT",
                })
            else:
                add_fact("esg_women_workforce_pct", np.nan, "", "pct", "NR", "XBRL_S1_Q20")

            # 8. Independent directors (%) — extracted from Annual Report Corporate Governance Board tables
            id_info = _VERIFIED_INDEPENDENT_DIRECTORS.get((sym, fy))
            if id_info:
                id_val, id_status, id_doc, id_page, id_ts = id_info
                rows.append({
                    "company_id": sym,
                    "fiscal_year": fy,
                    "indicator_id": "esg_independent_directors_pct",
                    "value": float(id_val) if (id_val is not None and not pd.isna(id_val)) else np.nan,
                    "unit_raw": "directors/directors" if id_status == "VALUE" else "",
                    "unit_std": "pct",
                    "status": id_status,
                    "source_doc": id_doc,
                    "page": id_page,
                    "filed_timestamp": id_ts,
                    "available_date": cal.next_trading_day(id_ts, buffer_days=1),
                    "restated_flag": False,
                    "entered_by": "PDF_VERIFIED_REVIEW" if id_status == "VALUE" else "XBRL_PARSER",
                    "verified_by": "PILOT_PDF_AUDIT" if id_status == "VALUE" else "PENDING_SECOND_REVIEWER",
                })
            else:
                add_fact("esg_independent_directors_pct", np.nan, "", "pct", "NC", "CG_REPORT_OR_AR")

    df_esg = pd.DataFrame(rows).sort_values(["company_id", "fiscal_year", "indicator_id"]).reset_index(drop=True)
    validate_columns(df_esg, "esg_facts")
    save_dual(df_esg, INTERIM_DIR / "esg_facts")
    return df_esg
