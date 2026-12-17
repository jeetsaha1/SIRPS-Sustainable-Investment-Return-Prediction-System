# SIRPS — Sustainable Investment Return Prediction System

[![Live Website](https://img.shields.io/badge/Live%20Website-sirps--web.onrender.com-146ef5)](https://sirps-web.onrender.com)
[![Universe](https://img.shields.io/badge/NSE%20Clean%20Energy-21%20Firms-0f9d58)]()
[![Data Window](https://img.shields.io/badge/Sample%20Window-2015--01%20to%202026--12-146ef5)]()
[![Tests](https://img.shields.io/badge/Pytest%20Suite-13%2F13%20Passed-success)]()
[![Web App](https://img.shields.io/badge/Web%20Stack-HTML%20%2F%20CSS%20%2F%20JS%20%2B%20SQLite-08080a)]()

> **Live Web App:** **[https://sirps-web.onrender.com](https://sirps-web.onrender.com)** *(hosted on Render; first wake-up from sleep takes ~30s)*

**SIRPS** is an end-to-end, real-world quantitative equity research pipeline and full-stack web platform studying the Indian clean-energy and energy-transition sector. It evaluates whether **point-in-time SEBI Business Responsibility and Sustainability Reporting (BRSR)** disclosures improve out-of-sample cross-sectional prediction of **63-trading-day excess returns over the NIFTY 50 TRI** across shifting causal market regimes (`Bull`, `Neutral`, `Bear`).

---

## Table of Contents

1. [Plain-English Overview](#1-plain-english-overview)
2. [Research Questions & Core Answers](#2-research-questions--core-answers)
3. [System Architecture](#3-system-architecture)
4. [Qualifying 21-Company Universe](#4-qualifying-21-company-universe)
5. [Anti-Leakage & Point-in-Time Governance](#5-anti-leakage--point-in-time-governance)
6. [Empirical Findings & Kaggle Results](#6-empirical-findings--kaggle-results)
7. [Full-Stack Web Platform (`web/` + `sirps.db`)](#7-full-stack-web-platform)
8. [Quick Start & Commands](#8-quick-start--commands)
9. [Repository Structure](#9-repository-structure)
10. [Limitations & Academic Disclaimer](#10-limitations--academic-disclaimer)

---

## 1. Plain-English Overview

If you do not have a quantitative finance background, SIRPS answers one practical question:

> *"Using only public stock prices, financial statements, market weather, and official sustainability (ESG) reports that were actually filed **before** each investment decision, can machine learning identify which Indian clean-energy stocks are most likely to beat the broader market (`NIFTY 50 TRI`) over the next quarter (63 trading days)?"*

Everything is built around **four core pillars**:
1. **Zero Cheating (`Point-in-Time` + `+1` Day Buffer):** Financial results and BRSR sustainability reports enter features strictly one trading session *after* their official NSE filing timestamp. Missing sustainability disclosures stay `"Not Reported"` (`NaN`) rather than being falsely filled with zeros.
2. **Causal Market Weather (`Bull / Neutral / Bear`):** Index conditions are labeled causally from NIFTY 50 `50`-day vs. `200`-day moving averages, trailing `252`-day drawdown, and a `10`-day confirmation filter.
3. **Matched ESG Ablation (`A'` vs `B`) & `100x` Placebos (`Experiment P`):** Models without ESG (`A'`) and models with BRSR ESG (`B`) are evaluated on identical company-dates, then benchmarked against `100` within-year randomly shuffled ESG runs to prove gains are not accidental.
4. **Risk-Aware Predictions (`Conformal 80%` Intervals):** Instead of brittle point guesses, every forecast outputs calibrated `80%` upper/lower bands alongside top-`K` net portfolio simulations after transaction costs.

---

## 2. Research Questions & Core Answers

| Research Question | What Was Tested | Observed Empirical Answer |
| :--- | :--- | :--- |
| **RQ1 — Benchmarks & Alpha** | Walk-forward `Ridge`, `RandomForest` (2015–18 grid-frozen) vs. `Zero`, `ExpandingMean`, `MomentumRank`, `SimpleFactorRidge` (`2019–2025`, `347` dates) | Exact point `OOS R²` vs `Zero` is negative (`-0.087` RF, `-0.245` Ridge). **`A_RandomForest`** achieves `+0.0422` Rank-IC (`p = 0.088` 63d-boot) and delivers **`+55.86%` net CAGR (`Sharpe 1.688`)** on staggered `21`-day Top-5 cohorts (`30 bps/side`), outperforming `1,000` random Top-5 clean-energy portfolios (`p = 0.001` CAGR, **`p = 0.042` Sharpe**). |
| **RQ2 — BRSR ESG Contribution** | Quarterly refits (`2023Q3–2025Q4`, `n=78` dates) & strict `--run-holdout` `2026` (`n=34` dates) comparing `A'` vs `B` vs Identity Control `C` | Primary H1 (`B_Ridge` vs `A'_Ridge` one-sided Clark–West): `p = 0.670` on sparse `2023–25`, **significant on `2026` Holdout (`p = 0.000`, daily `lag=62` `p = 0.032`)**. **`B_RandomForest`** lifts `2023–25` Rank-IC (`+0.0337 -> +0.0562`, 63d-boot `p = 0.046`), beats **`100/100`** ESG shuffles on Rank-IC (`p = 0.000`), and lifts `2026` Rank-IC (`+0.0141 -> +0.0676`, overlapping Identity Control `C` at `+0.0584`). |
| **RQ3 — Regime Sensitivity** | Performance stratified across confirmed `Bull`, `Neutral`, and `Bear` episodes | In `2023Q3–2025Q4`, **`B_RandomForest`** stays positive across `Bull`/`Neutral` while `MomentumRank` leads `2026` (`+0.1751` IC). |
| **RQ4 — Causal Uncertainty Calibration** | Split-conformal `80%` intervals strictly calibrated on `target_end_date < t` residuals | **`A_RandomForest`** captures **`87.1%` (Bear)**, **`84.2%` (Neutral)**, and **`81.7%` (Bull)** (`>= 80%` across every regime); `B_RandomForest` hits `91.1%` Bear, `83.4%` Neutral, and `73.8%` Bull. |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Raw Sources<br/>NSE Prices, Corp Actions, XBRL/PDF Filings<br/>BRSR Reports, NIFTY 50 / TRI, India VIX, RBI T-Bill"] --> B["PIT Data Engine (src/sirps/data)<br/>CA Adjustment Check (<=1.95% diff vs Yahoo)<br/>+1 Trading Day Availability Buffer"]
    B --> C["Feature & Regime Store (src/sirps/features)<br/>34 Non-ESG + 8 BRSR ESG + 2 Meta<br/>Causal Bull/Neutral/Bear Regimes (10d confirm)"]
    C --> D["Kaggle Research Suite (scripts/kaggle_train_full.py)<br/>Purged 63d/5d Walk-Forward (5 Seeds)<br/>Exp A, A' vs B, C, 100x P, Conformal, 2026 Holdout"]
    D --> E["Statistical Inference & Reports<br/>HAC DM, 1000x Block Bootstrap, 1000x Random Top-5<br/>HTML Report + 4 Figures"]
    B --> F["SQLite Database (data/sirps.db)<br/>21 Firms, 46,979 Prices, 576 ESG Facts<br/>19,456 OOS Forecasts + User Watchlist/Portfolios"]
    E --> F
    F --> G["Full-Stack Web Platform (web/ + server.py)<br/>Webflow-Style UI, Light/Dark Mode, 3-Stock Compare<br/>Live Top-K / Cost Simulator"]
```

---

## 4. Qualifying 21-Company Universe

Selected under Gate-3 business purity and liquidity screening (`>= INR 1.0 Cr` median 252-day ADTV; diversified multi-sector conglomerates such as `NTPC`, `EXIDEIND`, and `ARE&M` strictly excluded to avoid thematic dilution):

| Symbol | Company Name | Sector / Focus | Cohort | 252d Med ADTV (Cr) |
| :--- | :--- | :--- | :--- | :---: |
| `TATAPOWER` | The Tata Power Company Limited | Integrated Utilities, Renewables & EV Grid | Pilot / Core | 74.64 |
| `JSWENERGY` | JSW Energy Limited | Renewable Generation & Storage / Green H2 | Pilot / Core | 35.09 |
| `ADANIGREEN` | Adani Green Energy Ltd | Pure-Play Solar / Wind / Hybrid IPP | Core Multi-Year | 272.23 |
| `SUZLON` | Suzlon Energy Ltd | Wind Turbine & O&M Services | Core Multi-Year | 58.83 |
| `NHPC` | NHPC Ltd | Hydro & Renewable Power Generation | Core Multi-Year | 18.61 |
| `SJVN` | SJVN Ltd | Hydro, Solar & Wind Utility | Core Multi-Year | 4.24 |
| `OLECTRA` | Olectra Greentech Ltd | Electric Buses & Insulators | Core Multi-Year | 1.94 |
| `IONEXCHANG` | Ion Exchange (India) Ltd | Water & Wastewater Treatment | Core Multi-Year | 13.74 |
| `WABAG` | VA Tech Wabag Ltd | Water & Desalination Engineering | Core Multi-Year | 8.74 |
| `KPIGREEN` | KPI Green Energy Ltd | Solar & Hybrid Power Generation | Core Multi-Year | 38.97 |
| `INOXWIND` | Inox Wind Ltd | Wind Turbine Manufacturing & EPC | Core Multi-Year | 8.73 |
| `BORORENEW` | Borosil Renewables Ltd | Solar PV Glass Manufacturing | Core Multi-Year | 21.80 |
| `SWSOLAR` | Sterling & Wilson Renewable Energy Ltd | Utility-Scale Solar EPC | Core Multi-Year | 43.87 |
| `PRAJIND` | Praj Industries Ltd | Bioenergy & Ethanol Technology | Core Multi-Year | 28.68 |
| `GRAVITA` | Gravita India Ltd | Circular Lead / Plastic / Aluminum Recycling | Core Multi-Year | 4.10 |
| `GENUSPOWER` | Genus Power Infrastructures Ltd | Smart Metering & Grid Efficiency | Core Multi-Year | 3.56 |
| `AWHCL` | Antony Waste Handling Cell Ltd | Municipal Solid Waste & Waste-to-Energy | Core Multi-Year | 14.65 |
| `NTPCGREEN` | NTPC Green Energy Ltd | Pure-Play Renewable IPP (`2024` IPO) | 2024 IPO Cohort | 99.85 |
| `ACMESOLAR` | ACME Solar Holdings Ltd | Pure-Play Solar & Hybrid IPP (`2024` IPO) | 2024 IPO Cohort | 43.35 |
| `WAAREEENER` | Waaree Energies Ltd | Solar PV Module Manufacturing (`2024` IPO) | 2024 IPO Cohort | 665.05 |
| `PREMIERENE` | Premier Energies Ltd | Solar Cell & Module Mfg (`2024` IPO) | 2024 IPO Cohort | 210.58 |

---

## 5. Anti-Leakage & Point-in-Time Governance

- **Target Definition ([config/settings.yaml](config/settings.yaml)):**  
  $y_{\text{excess}, i, t} = \ln\!\left(\frac{P_{i, t+64}}{P_{i, t+1}}\right) - \ln\!\left(\frac{\text{TRI}_{t+64}}{\text{TRI}_{t+1}}\right)$
  computed from `entry_lag = 1` trading day after signal date `t` to `exit_lag = 64`, sampled every `5` trading days.
- **Chronological Splitting:** Every expanding fold enforces a `63`-trading-day target purge (`target_end_date <= embargo_cutoff`) plus a `5`-trading-day embargo before `test_start`.
- **Corporate Actions QA:** Adjusted prices reconcile NSE equity series (`EQ`/`BE`/`SM`/`BZ` merges), bonus issues, splits, demergers (`BORORENEW` `2020-03-06`), and historical dividends vs. Yahoo Finance within **`0.0%–1.95%`** cumulative factor discrepancy across all `21` tickers.
- **8 Pre-Registered SEBI BRSR Indicators (`config/esg_indicators.csv`):**
  - `esg_renewable_share` (`GJ/GJ`)
  - `esg_energy_intensity` (`GJ / INR Cr`)
  - `esg_emissions_intensity` (`tCO2e / INR Cr`)
  - `esg_water_intensity` (`kL / INR Cr`)
  - `esg_waste_recovery_rate` (`MT/MT`)
  - `esg_ltifr` (`per 1M hrs`)
  - `esg_women_workforce_pct` (`%`)
  - `esg_independent_directors_pct` (`% Board`)
  - Plus `esg_coverage_ratio`, `esg_missing_count`, and per-indicator missingness flags inside `70%` training-coverage-filtered folds.

---

## 6. Empirical Findings & Kaggle Results

All modeling follows the frozen protocol ([`results/sirps_outputs/model_cards.json`](results/sirps_outputs/model_cards.json)): `2015–2018` dev tuning (`RandomForest: n=300, max_depth=5, min_samples_leaf=100, max_features=0.5`), historical `entry_date` gating (`7,421` sampled rows; `1,389` ESG-eligible rows), quarterly `A'/B/C/P` refits, staggered `21`-day cohort backtests at `0.3%` (`30 bps`) one-way cost, and causal `target_end_date < t` conformal calibration. *(Running `python -u scripts/kaggle_train_full.py --run-holdout` on Kaggle adds `XGBoost` from the identical pre-registered grid.)*

### 6.1 Experiment A (`2019–2025` Walk-Forward) & Staggered `21`-Day Top-5 Portfolio (`30 bps/side`)

| Model | Mean RMSE | Mean OOS R² | Dir Acc | Mean Rank-IC | 21d Staggered Cohorts | Net CAGR | Sharpe (vs T-Bill) | 63d L/S Spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Zero` | 0.2522 | 0.0000 | 50.4% | — | — | — | — | — |
| `ExpandingMean` | 0.2569 | -0.0571 | 47.9% | — | — | — | — | — |
| `MomentumRank` | **0.2502** | **+0.0147** | **55.8%** | -0.0140 | — | — | — | — |
| `SimpleFactorRidge` | 0.2566 | -0.0525 | 53.1% | +0.0049 | — | — | — | — |
| `A_Ridge` | 0.2829 | -0.2446 | 49.5% | +0.0170 | 87 | +38.00% | 1.320 | +0.66% |
| **`A_RandomForest`** | 0.2594 | -0.0869 | 51.3% | **+0.0413** | 87 | **+55.86%** | **1.688** | **+5.77%** |
| *Equal-Weight Universe (@30bps)* | — | — | — | — | 87 | *+41.25%* | — | — |
| *NIFTY 50 TRI Benchmark* | — | — | — | — | 87 | *+15.49%* | — | — |

![Portfolio Equity Curves](results/sirps_outputs/fig1_portfolio_equity_curves.png)

### 6.2 Quarterly Refits: Matched Non-ESG (`A'`) vs `+BRSR` (`B`) vs Identity Control (`C`) & `2026` Holdout

| Split | Family | A' RMSE | B RMSE | C RMSE | A' Rank-IC | B Rank-IC | C Rank-IC | Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2023Q3–2025Q4` Quarterly | `RandomForest` | 0.1840 | 0.1845 | **0.1836** | +0.0337 | **+0.0562** | +0.0489 | `B` beats `A'` (`boot p = 0.046`) & `100/100` shuffles (`p = 0.000`); overlaps `C` |
| `2023Q3–2025Q4` Quarterly | `Ridge` | **0.2164** | 0.4139 | 0.4151 | **+0.3012** | +0.1743 | +0.2080 | Small-`n` linear instability; H1 Clark–West `p = 0.670` (honest null) |
| **Strict `2026` Holdout** | **`RandomForest`** | **0.2112** | 0.2139 | **0.2112** | +0.0141 | **+0.0676** | +0.0584 | Highest 2026 tree Rank-IC with BRSR (`+0.0676` vs `+0.0141` `A'`) |
| **Strict `2026` Holdout** | **`Ridge`** | **0.2241** | 0.2480 | 0.3072 | -0.0431 | **+0.0369** | +0.0663 | **H1 Clark–West passes (`p = 0.000`, `daily lag=62` `p = 0.032`)** |

![ESG Ablation and 2026 Holdout](results/sirps_outputs/fig2_esg_ab_and_holdout2026.png)

### 6.3 Placebos (`Experiment P`), Formal Inference & Causal Conformal (`target_end_date < t`)

- **100-Permutation Within-Year ESG Placebo (`exp_p_placebo_rf.csv`):** Real `B_RandomForest` **Rank-IC `+0.0562`** beat **`100 / 100`** shuffled-ESG permutations (`mean -0.0029`, **`p = 0.000`**); Real `RMSE 0.18448` vs placebo mean `0.18454` (`p = 0.090`).
- **Clark–West H1, DM & `63d` Moving-Block Bootstrap (`statistical_inference.csv`):**
  - Primary H1 (`B_Ridge` vs `A'_Ridge` one-sided Clark–West): `2023Q3–2025Q4` `p = 0.670` (null); **`2026` Holdout `p = 0.000`** (`p_daily62 = 0.0319`).
  - `B_RandomForest` vs `A'_RandomForest` (`2023Q3–2025Q4`): `63d`-block bootstrap Rank-IC lift `+0.0155` (**`p = 0.046`**); vs Identity Control `C_RandomForest` (`p > 0.8` DM, indicating substantial overlap with persistent firm/sector characteristics).
- **`1,000` Random Top-5 Staggered `21d` Benchmark @ `30 bps` (`random_benchmark_test.csv`):** `A_RandomForest` net CAGR **`55.86%`** (`rand mean 39.65%`, **`p = 0.001`**) and net Sharpe **`1.6879`** (`rand mean 1.4236`, **`p = 0.042`**).
- **Causal `80%` Conformal Coverage (`conformal_coverage_report.csv`):** `A_RandomForest` captures **`87.1%` (Bear)**, **`84.2%` (Neutral)**, and **`81.7%` (Bull)** using strictly matured `target_end_date < t` residuals.

| Regime Metrics & Feature Importance | 100x ESG Placebo Null Distributions |
| :---: | :---: |
| ![Regimes and Feature Importance](results/sirps_outputs/fig3_regime_performance_and_features.png) | ![Placebo Distributions](results/sirps_outputs/fig4_placebo_distributions.png) |

---

## 7. Full-Stack Web Platform

Implemented in [`src/sirps/web/`](src/sirps/web/) + [`web/`](web/) backed by SQLite (`data/sirps.db`), avoiding static HTML reports or synthetic Streamlit shells:

- **Discover Showcase (`#overview`):** Webflow-inspired header, live Light/Dark theme switch (`localStorage`), real-time search (`/` shortcut), rectangular cohort/ESG filters, live 6-month price sparkline cards, and 3-stock side-by-side comparison (`#compare`).
- **Market Weather (`#weather`):** Shaded NIFTY 50 causal regime chart (`1Y`–`MAX`), India VIX, RBI T-bill rate, latest `A_XGBoost` top picks, and BRSR reporting leaders.
- **Company Dossier (`#company/<SYM>`):** Normalized stock vs. NIFTY 50 TRI chart, `80%` conformal forecast cone, interactive SQLite Watchlist thesis editor, full BRSR PDF/XBRL disclosure audit table, and quarterly PIT earnings.
- **Portfolio Lab & Watchlist (`#simulator`):** Interactive sliders for `Top-K (1–10)` and `Transaction Cost (0–60 bps/side)` that recompute real portfolios from `oos_predictions`, display live picks, and save strategies persistently in `saved_portfolios` alongside editable `watchlist_items`.
- **Research Proof (`#research`):** Interactive tabs for Experiment A + `1,000`-random portfolio histogram + sensitivity grid, ESG Ablation + `2026` Holdout, `100x` Placebos + Top-12 Features, Regimes, and `80%` Conformal calibration.
- **Plain-English Guide (`#methodology`):** Zero-jargon walkthrough of metrics, leakage controls, and all 8 BRSR indicators.

### Core REST Endpoints (`server.py`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/overview` | Latest regime, VIX, RBI rate, Watchlist/ESG counts, top XGB cohort & ESG leaders |
| `GET` | `/api/screener` | Search, cohort/ESG/watchlist filters, dynamic sorting + 6-month `spark` price arrays |
| `GET` | `/api/company/<SYM>` | Full dossier: adjusted prices, quarterly PIT, BRSR facts, OOS predictions, watchlist state |
| `GET` | `/api/regimes` | Historical NIFTY 50, MA50/MA200, drawdown, VIX, and confirmed regimes |
| `GET` | `/api/research` | All Kaggle CSVs, HAC/bootstrap inference, `1,000`-random test, sensitivity, conformal capture |
| `POST` | `/api/simulate` | Live custom Top-K / cost / ESG portfolio simulation + optional persistent save to SQLite |
| `GET`/`POST`/`DELETE` | `/api/watchlist` | Persistent Watchlist CRUD (`conviction`, `target_weight`, `notes`) in `sirps.db` |
| `GET`/`DELETE` | `/api/portfolios` | List or remove saved portfolio simulation scenarios in `sirps.db` |
| `GET` | `/healthz` | Lightweight service health-check probe (`{"status": "ok"}`) |

---

## 8. Quick Start & Commands

### 1. Clone & Install Dependencies
```powershell
git clone https://github.com/jeetsaha1/SIRPS-Sustainable-Investment-Return-Prediction-System.git
cd SIRPS-Sustainable-Investment-Return-Prediction-System
pip install -r requirements.txt
```
*(No external JS/CSS build step required; `web/charts.js` renders crisp HiDPI HTML5 Canvas charts natively offline.)*

### 2. Launch the Interactive Full-Stack Website
```powershell
python scripts/run_website.py
```
Open **http://127.0.0.1:8000** in your browser. On startup, `run_website.py` automatically creates and seeds `data/sirps.db` (`21` companies, `46,979` price rows, `3,204` regime rows, `576` ESG facts, `26,508` OOS forecasts) from the versioned `.parquet` and `.csv` artifacts.

### 3. Run Automated QA, Leakage & Web App Tests
```powershell
python -m pytest tests/test_realworld_pilot.py tests/test_web_app.py -v
```
Expected: **`13 passed`** (`10` real-world calendar/`ffill<=3`/`entry_date`/regime/target/PIT/ESG/purge/causal-conformal/null checks + `3` DB/REST API/simulator/frontend asset checks).

### 4. Recompute Inference, Figures, or Run Kaggle Training
```powershell
# Recompute Section 10/13 Clark-West H1, DM, Holm, 63d bootstrap & 1,000-random staggered benchmark
python -u scripts/compute_statistical_inference.py

# Regenerate PNG charts & final HTML report
python -u scripts/generate_final_report.py

# Run full protocol-compliant experiment suite (add --run-holdout only for one-time 2026 evaluation)
python -u scripts/kaggle_train_full.py --run-holdout
```
*(Rebuilding raw exchange ingestion via `python -u -m sirps.pipeline` requires the local raw `data/raw/` NSE/BSE/XBRL archives ignored from Git due to `~1 GB` annual report PDF/ZIP size.)*

### 5. Cloud Deployment on Render (`render.yaml`)
The live web application is deployed via [render.yaml](render.yaml) and [requirements-web.txt](requirements-web.txt):
- **Build:** `pip install -r requirements-web.txt && PYTHONPATH=src python -c "from sirps.web.db import build_database; print(build_database(force_refresh=True))"`
- **Start:** `python -u scripts/run_website.py` (automatically binds `0.0.0.0:$PORT`)
- **Health Check:** `GET /healthz`
- **Live URL:** **[https://sirps-web.onrender.com](https://sirps-web.onrender.com)**

---

## 9. Repository Structure

```text
SIRPS/
├── config/                    # Protocol settings, 34 non-ESG + 10 ESG features, BRSR indicators
├── data/
│   ├── interim/               # Adjusted prices, market daily, PIT quarterly/annual, BRSR ESG facts (.parquet)
│   ├── processed/             # company_master, regime_daily, model_dataset, latest_features, universe screening
│   ├── kaggle_bundle/         # Self-contained upload package + kaggle_train_full.py
│   └── sirps.db               # Local SQLite database auto-generated on launch (gitignored)
├── results/
│   ├── sirps_outputs/         # Kaggle CSVs, HAC inference, 1000-random test, sensitivity, 4 PNG charts
│   ├── pilot_inspection/      # Local audit HTML & 4 QA plots
│   └── SIRPS_Final_Research_Report.html
├── scripts/
│   ├── run_website.py         # Production HTTP + SQLite web app launcher (port 8000)
│   ├── kaggle_train_full.py   # Full walk-forward training, Experiments A/A'/B/C/P & 2026 holdout
│   ├── compute_statistical_inference.py # HAC DM, 1000x block bootstrap, 1000-random & sensitivity
│   └── generate_final_report.py # RF Experiment P check + 4 figures + HTML report generator
├── src/sirps/
│   ├── common/                # Paths & YAML/CSV schema loaders
│   ├── data/                  # Corporate actions, adjusted prices, PIT fundamentals, BRSR ESG ingestion
│   ├── features/              # Technical, fundamental, ESG builders, PIT joins & targets
│   ├── regime/                # Causal NIFTY 50 regime classifier
│   ├── modeling/              # Purged chronological folds & baseline estimators
│   ├── pipeline.py            # End-to-end 21-company dataset + Kaggle bundle builder
│   └── web/                   # SQLite seeder (db.py) & REST API + simulator (server.py)
├── web/                       # Multi-view HTML5 / CSS3 (Light & Dark) / JS + Canvas chart frontend
├── tests/                     # Real-world leakage QA suite (8 tests) & web/DB API tests (3 tests)
├── .gitignore
├── pytest.ini
├── render.yaml                # Render Blueprint deployment spec (sirps-web)
├── requirements-web.txt       # Minimal web/SQLite runtime dependencies for Render
├── requirements.txt           # Full research + local pipeline dependencies
└── app.py                     # Legacy synthetic Streamlit prototype shell (superseded by scripts/run_website.py)
```

---

## 10. Limitations & Academic Disclaimer

- **Sample Span of SEBI BRSR:** Mandatory SEBI BRSR filings only reach wide coverage starting `FY2022–23`–`FY2025–26`; early `2023–2024` ESG folds have small training counts (`33–149` rows), causing linear `B_Ridge` collinearity blow-ups and `B_XGBoost` overfitting until sample coverage matured in `2026` (`train_n = 622`).
- **Universe Survivorship & Sector Tailwinds:** Clean-energy equities experienced elevated volatility (`~43–50%` annualized) and strong cyclical growth over `2019–2025`; cross-sectional `Rank-IC` and long-short spreads are more reliable gauges of skill than raw CAGR.
- **Research Disclaimer:** All forecasts, conformal intervals, and backtests represent empirical historical simulation under modeled transaction friction (`10–50 bps/side`), **not live financial or investment advice**.
