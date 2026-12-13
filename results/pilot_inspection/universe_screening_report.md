# SIRPS Gate 3 Universe Screening Report

**Generated from:** [`universe_screening.csv`](file:///D:/VSCODE/SIRPS/data/processed/universe_screening.csv) (and raw quantitative screen [`universe_screening_raw.csv`](file:///D:/VSCODE/SIRPS/data/processed/universe_screening_raw.csv))  
**Scope:** Real-world NSE sustainability-aligned universe screening against the pre-registered **SIRPS Gate 3** rules (`>=50%` qualifying sustainability revenue/capacity, `>= INR 1 Cr` ADTV liquidity, `>= 2` Annual Reports + BRSR filings, `>= 252` trading days warm-up).

---

## 1. Executive Summary

| Screening Bucket | Count | Symbols | Gate 3 Disposition |
|---|---:|---|---|
| **Blueprint Pilot Candidates** (`CORE_CANDIDATE_PILOT`) | **2** | `TATAPOWER`, `JSWENERGY` | Pass liquidity/history/BRSR; require dated `entry_date` when clean capacity/revenue crossed `>=50%` (thermal-heavy pre-2020/2021) |
| **Multi-Year Core Candidates** (`CORE_CANDIDATE`) | **15** | `ADANIGREEN`, `SUZLON`, `NHPC`, `SJVN`, `OLECTRA`, `IONEXCHANG`, `WABAG`, `KPIGREEN`, `INOXWIND`, `BORORENEW`, `SWSOLAR`, `PRAJIND`, `GRAVITA`, `GENUSPOWER`, `AWHCL` | Pass all quantitative checks (`1,185`–`3,193` trading days, `INR 19.26`–`371.88 Cr` mean ADTV, `6`–`18` ARs, BRSR verified). Final dual-reviewer audit needed for `OLECTRA` & `PRAJIND` transition dates |
| **2024-IPO Pure-Play Core** (`CORE_CANDIDATE_SHORT_HIST`) | **4** | `NTPCGREEN`, `ACMESOLAR`, `WAAREEENER`, `PREMIERENE` | Pass all quantitative checks (`506`–`564` trading days, `INR 57.86`–`348.83 Cr` mean ADTV, `2`–`3` ARs, BRSR verified); enter rolling folds in late 2025/2026+ after `252d` warm-up |
| **Rejected — Legacy Mix** (`REJECTED_LEGACY_MIX`) | **2** | `EXIDEIND`, `ARE&M` | Excluded from Core unless segment disclosures verify Li-ion / New Energy `>=50%` (currently legacy lead-acid dominant) |
| **Rejected — Thermal Core** (`REJECTED_THERMAL_CORE`) | **1** | `NTPC` | Excluded from Core (`<50%` clean generation vs coal thermal fleet) |
| **Total Screened** | **24** | — | **21 Core Candidates** (`17` multi-year + `4` 2024 IPOs); **3 Excluded** |

> **Target check:** Plan requires target **20–30 companies** (minimum **15** passing rules without relaxing thresholds). With **17** multi-year Core Candidates (and **21** total including 2024-IPO pure plays), the screened universe clears both the minimum (`15`) and target (`20–30`) thresholds while strictly excluding `NTPC`, `EXIDEIND`, and `ARE&M`.

---

## 2. Quantitative Screening Table (All 24 Candidates)

| Symbol | Category / Bucket | Trading Days (`Start -> End`) | 252d ADTV Mean / Median (INR Cr) | AR Count (`Latest FY`) | NSE BRSR | Decision | Reviewer Action |
|---|---|---:|---:|---:|---|---|---|
| `TATAPOWER` | `Core (Grid/Renewables/EV)` | `3193` (`2014-01-01 -> 2026-12-11`) | `215.96 / 173.23` | `17` (`2025-2026`) | `True` (`10-Jun-2026`) | `CORE_CANDIDATE_PILOT` | Verify historical `>=50%` date (thermal-heavy pre-2020) |
| `JSWENERGY` | `Core (Renewables/Storage)` | `3193` (`2014-01-01 -> 2026-12-11`) | `155.05 / 112.40` | `17` (`2025-2026`) | `True` (`16-Jun-2026`) | `CORE_CANDIDATE_PILOT` | Verify historical `>=50%` date (thermal-heavy pre-2021) |
| `ADANIGREEN` | `Core (Renewable Generation)` | `2095` (`2018-06-18 -> 2026-12-11`) | `371.88 / 282.03` | `9` (`2025-2026`) | `True` (`05-Aug-2026`) | `CORE_CANDIDATE` | Pure-play solar/wind/hybrid IPP since 2018 listing |
| `SUZLON` | `Core (Renewable Equipment/O&M)` | `3193` (`2014-01-01 -> 2026-12-11`) | `343.87 / 274.08` | `18` (`2025-2026`) | `True` (`15-Aug-2026`) | `CORE_CANDIDATE` | 100% wind turbine & renewable O&M |
| `NHPC` | `Core (Hydro/Renewable Generation)` | `3193` (`2014-01-01 -> 2026-12-11`) | `126.27 / 89.06` | `18` (`2025-2026`) | `True` (`05-Aug-2026`) | `CORE_CANDIDATE` | Pure-play hydro & renewable utility |
| `SJVN` | `Core (Hydro/Renewable Generation)` | `3193` (`2014-01-01 -> 2026-12-11`) | `36.68 / 20.81` | `17` (`2025-2026`) | `True` (`06-Aug-2026`) | `CORE_CANDIDATE` | Pure-play hydro & solar/wind utility |
| `OLECTRA` | `Core (EV Manufacturing)` | `3193` (`2014-01-01 -> 2026-12-11`) | `79.89 / 41.44` | `17` (`2025-2026`) | `True` (`31-Aug-2026`) | `CORE_CANDIDATE` | Verify exact FY year EV buses crossed 50% vs polymer insulators |
| `IONEXCHANG` | `Core (Water/Wastewater)` | `1185` (`2022-02-22 -> 2026-12-11`) | `19.26 / 9.16` | `6` (`2025-2026`) | `True` (`18-Aug-2026`) | `CORE_CANDIDATE` | Pure-play water & wastewater treatment (NSE listed Feb 2022) |
| `WABAG` | `Core (Water/Wastewater)` | `3193` (`2014-01-01 -> 2026-12-11`) | `92.20 / 55.80` | `16` (`2025-2026`) | `True` (`20-Jul-2026`) | `CORE_CANDIDATE` | Pure-play water & wastewater treatment since 2014+ |
| `KPIGREEN` | `Core (Renewable Generation)` | `1330` (`2021-07-27 -> 2026-12-11`) | `76.32 / 32.12` | `6` (`2025-2026`) | `True` (`05-Sep-2026`) | `CORE_CANDIDATE` | Pure-play solar/hybrid IPP & CPP (listed Jul 2021) |
| `INOXWIND` | `Core (Renewable Equipment/EPC)` | `2884` (`2015-04-09 -> 2026-12-11`) | `109.27 / 83.87` | `12` (`2025-2026`) | `True` (`03-Sep-2026`) | `CORE_CANDIDATE` | Pure-play wind turbine & EPC (listed Apr 2015) |
| `BORORENEW` | `Core (Solar Supply Chain)` | `2111` (`2018-05-25 -> 2026-12-11`) | `30.76 / 21.07` | `9` (`2025-2026`) | `True` (`01-Aug-2026`) | `CORE_CANDIDATE` | Pure-play solar PV glass (verify capacity/revenue classification) |
| `SWSOLAR` | `Core (Renewable EPC/O&M)` | `1809` (`2019-08-20 -> 2026-12-11`) | `45.17 / 25.27` | `7` (`2025-2026`) | `True` (`10-Jun-2026`) | `CORE_CANDIDATE` | Pure-play utility-scale solar EPC (listed Aug 2019) |
| `PRAJIND` | `Core (Bioenergy/Waste-to-Energy)` | `3193` (`2014-01-01 -> 2026-12-11`) | `67.03 / 26.17` | `16` (`2025-2026`) | `True` (`21-Jul-2026`) | `CORE_CANDIDATE` | Verify bioenergy + wastewater share >=50% vs brewery/process |
| `GRAVITA` | `Core (Circular Recycling)` | `3193` (`2014-01-01 -> 2026-12-11`) | `36.75 / 28.88` | `16` (`2025-2026`) | `True` (`02-Sep-2026`) | `CORE_CANDIDATE` | Lead, aluminum, plastic & rubber recycling |
| `GENUSPOWER` | `Core (Grid Efficiency/Smart Meters)` | `3193` (`2014-01-01 -> 2026-12-11`) | `46.28 / 22.87` | `17` (`2025-2026`) | `True` (`03-Sep-2026`) | `CORE_CANDIDATE` | Smart electricity metering & grid efficiency solutions |
| `AWHCL` | `Core (Waste Management/WtE)` | `1469` (`2021-01-01 -> 2026-12-11`) | `20.60 / 3.78` | `6` (`2025-2026`) | `True` (`29-Jul-2026`) | `CORE_CANDIDATE` | Municipal solid waste collection & waste-to-energy (listed Jan 2021) |
| `NTPCGREEN` | `Core (Renewable Gen, 2024 IPO)` | `506` (`2024-11-27 -> 2026-12-11`) | `66.36 / 26.43` | `2` (`2025-2026`) | `True` (`05-Aug-2026`) | `CORE_CANDIDATE_SHORT_HIST` | Pure-play renewables; 506 trading days (eligible late-2025/2026+) |
| `ACMESOLAR` | `Core (Renewable Gen, 2024 IPO)` | `514` (`2024-11-13 -> 2026-12-11`) | `57.86 / 36.07` | `3` (`2025-2026`) | `True` (`03-Sep-2026`) | `CORE_CANDIDATE_SHORT_HIST` | Pure-play renewables; 514 trading days (eligible late-2025/2026+) |
| `WAAREEENER` | `Core (Solar PV Mfg, 2024 IPO)` | `526` (`2024-10-28 -> 2026-12-11`) | `348.83 / 222.73` | `2` (`2025-2026`) | `True` (`03-Sep-2026`) | `CORE_CANDIDATE_SHORT_HIST` | Pure-play solar modules; 526 trading days (eligible late-2025/2026+) |
| `PREMIERENE` | `Core (Solar Cell/Mfg, 2024 IPO)` | `564` (`2024-09-03 -> 2026-12-11`) | `150.64 / 108.36` | `3` (`2025-2026`) | `True` (`29-Aug-2026`) | `CORE_CANDIDATE_SHORT_HIST` | Pure-play solar cells/modules; 564 trading days (eligible late-2025/2026+) |
| `EXIDEIND` | `Exclude/Transition Check` | `3193` (`2014-01-01 -> 2026-12-11`) | `112.85 / 64.24` | `17` (`2025-2026`) | `True` (`16-Jun-2026`) | `REJECTED_LEGACY_MIX` | Primarily legacy lead-acid batteries; verify Li-ion share (<50%) |
| `ARE&M` | `Exclude/Transition Check` | `3193` (`2014-01-01 -> 2026-12-11`) | `70.69 / 30.75` | `17` (`2025-2026`) | `True` (`17-Jul-2026`) | `REJECTED_LEGACY_MIX` | Primarily legacy lead-acid batteries; verify New Energy share (<50%) |
| `NTPC` | `Rejected (Blueprint Flagged)` | `3193` (`2014-01-01 -> 2026-12-11`) | `372.65 / 330.86` | `17` (`2025-2026`) | `True` (`04-Aug-2026`) | `REJECTED_THERMAL_CORE` | Majority coal thermal generation; fails `>=50%` sustainability rule |

---

## 3. Notes on Historical Eligibility & Expansion Discipline

1. **No Look-Ahead Membership:** Companies enter a rolling train/validation/test fold strictly at `max(entry_date, listing_date + 252 trading days)` using historical eligibility evidence (never backfilling `TATAPOWER`, `JSWENERGY`, or `OLECTRA` across years where legacy/thermal revenue or capacity exceeded 50%).
2. **Next Expansion Step (Gate 3 Download):** When approved to download the expanded dataset, collect all 6 company-level categories (`prices`, `corporate_actions`, `quarterly/annual financials + filing dates`, `Annual Reports + BRSR/XBRL`, `shares/liquidity`, `eligibility_record.json`) for the **21 Core Candidates** (or **17** multi-year Core Candidates first, optionally adding the 4 2024 IPOs), reusing the already-downloaded `data/raw/shared/` benchmarks, VIX, T-bills, and NSE calendar.
