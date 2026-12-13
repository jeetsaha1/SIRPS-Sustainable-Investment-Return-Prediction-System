# Sustainable Investment Return Prediction System (SIRPS)

> **Real-World Empirical Research & Full-Stack Web Platform**  
> **Universe:** 21 Gate-3-Qualified Indian Clean-Energy & Transition Equities (`NSE_INDIA`)  
> **Horizon:** 63 Trading Days (`entry_lag = 1`, `exit_lag = 64`) | **Benchmark:** NIFTY 50 TRI | **Cutoff:** `2026-12-11`

---

## 1. Overview

**SIRPS** investigates whether **point-in-time SEBI Business Responsibility and Sustainability Reporting (BRSR)** ESG disclosures improve out-of-sample cross-sectional prediction of 63-day excess stock returns over the **NIFTY 50 TRI** across changing causal market regimes (`Bull`, `Neutral`, `Bear`).

Unlike static research scripts or synthetic prototypes, this repository includes:
1. **Verified Real-World Ingestion & Leakage-Free Feature Pipeline (`src/sirps/`):**
   - **21 Qualifying NSE Equities:** `17` multi-year firms + `4` 2024 clean-energy IPOs (`46,979` adjusted price rows, `<= 1.95%` cumulative adjustment diff vs. Yahoo across all tickers).
   - **Point-in-Time Governance (`+1` trading day buffer):** `559` quarterly financial filings, `238` annual BS/CF records, and `576` BRSR ESG & board governance facts (`NR`/`NC` kept as `NaN`, never zero-filled).
   - **Causal Market Regimes (`3,204` days):** NIFTY 50 `MA50` vs. `MA200`, `252`-day drawdown, and `10`-day confirmation.
   - **Model Dataset (`model_dataset.parquet`):** `8,057` sampled 5-day rebalance rows (`2015-01-16` to `2026-09-02`), including `1,484` ESG-eligible rows and `714` strict `2026` holdout rows (`646` ESG-matched).
2. **Full Experiment Suite (`scripts/kaggle_train_full.py` & `results/sirps_outputs/`):**
   - **Experiment A (`2019–2025`):** Walk-forward evaluation (`Ridge`, `RandomForest`, `XGBoost` vs `Zero`, `ExpandingMean`, `SimpleFactorRidge`) with `63d` purge + `5d` embargo across `5` seeds.
   - **Experiments A' vs B (`2023–2025` & Strict `2026` Holdout):** Matched-sample ESG ablation.
   - **Experiment P (`100` Within-Year ESG Shuffles):** Placebo tests on `XGBoost` and `RandomForest` (`scripts/generate_final_report.py`).
   - **Experiment C, Conformal Uncertainty & Statistical Inference (`scripts/compute_statistical_inference.py`):** Regime-stratified metrics, `80%` split-conformal intervals, Newey-West HAC Diebold–Mariano tests, `1,000` block bootstraps, and `1,000` random Top-5 portfolio benchmarks.
3. **Full-Stack Web Platform (`web/` + `src/sirps/web/` + `data/sirps.db`):**
   - Interactive HTML/CSS/JS frontend (Webflow-inspired showcase, Light/Dark theme switcher, 6-month price sparklines, 3-stock side-by-side comparison, custom Top-K/cost portfolio simulator, and persistent SQLite Watchlist + Saved Scenarios).

---

## 2. Key Empirical Results

- **Cross-Sectional Ranking & Portfolio Utility (Experiment A, `2019–2025`):**
  - Exact point-prediction `OOS R²` vs `Zero` is negative (`-0.05` to `-0.23`), expected for noisy 3-month stock returns.
  - **`A_XGBoost`** achieves statistically significant ranking (**`Rank-IC +0.0940`**, bootstrap `95% CI [+0.031, +0.162]`, **`p = 0.003`**; positive in Bull `+0.097`, Neutral `+0.092`, and Bear `+0.073`).
  - Top-5 net portfolio (`20 bps/side`) achieves **`Sharpe 1.01`** vs `1,000` random clean-energy portfolios (`mean 0.77`, **`p = 0.036`**).
- **BRSR ESG Signal (Experiments A' vs B & `2026` Holdout):**
  - On `2023–2025` matched rows, **`B_RandomForest`** beats `A_prime_RandomForest` on RMSE (`DM HAC t = +3.54`, **`p = 0.0004`**), passes `100/100` ESG-shuffled placebos (`RMSE p = 0.000`), and doubles long-short spread (`+5.45% -> +11.15%`), led by **`esg_waste_recovery_rate`**.
  - On the **strict unseen `2026` holdout (`n = 646`)**, non-ESG models had negative Rank-IC (`-0.052` to `-0.065`), while **BRSR ESG flipped all three families positive** (`B_RandomForest +0.0736`, bootstrap `p = 0.022`; `B_XGBoost +0.0601`, bootstrap `p = 0.000`; `B_Ridge +0.0054`).
- **Conformal `80%` Uncertainty Calibration:** Empirical capture rates in Experiment A hit **`82.2%` (`RF`)**, **`81.8%` (`XGB`)**, and **`83.9%` (`Ridge`)**.

---

## 3. Quick Start

### Launch the Interactive Full-Stack Website
```powershell
python scripts/run_website.py
```
Then open **http://127.0.0.1:8000** in your browser.
- Automatically builds/verifies `data/sirps.db` from `data/interim/`, `data/processed/`, and `results/sirps_outputs/`.
- Supports Light/Dark mode, multi-company comparison, Watchlist persistence, and live Top-K / cost simulations.

### Run Local Feature Pipeline & Reports
```powershell
$env:PYTHONPATH='src'
python -u -m sirps.pipeline
python -u scripts/compute_statistical_inference.py
python -u scripts/generate_final_report.py
```
Visual audit reports are generated at `results/pilot_inspection/pilot_audit_report.html` and `results/SIRPS_Final_Research_Report.html`.

### Run Kaggle Full Training Script (Bundle in `data/kaggle_bundle/`)
```bash
python -u scripts/kaggle_train_full.py
```

### Run Automated QA, Leakage & Web App Tests
```powershell
python -m pytest tests/test_realworld_pilot.py tests/test_web_app.py -v
```

---

## 4. Repository Layout

```text
SIRPS/
├── config/                    # Protocol v0 settings, 34 non-ESG + 10 ESG features, indicator registry
├── data/
│   ├── raw/                   # Immutable pilot + 19 universe exchange/BRSR raw archives
│   ├── interim/               # Adjusted prices, market daily, PIT fundamentals, BRSR ESG facts
│   ├── processed/             # company_master, regime_daily, model_dataset, latest_features
│   ├── kaggle_bundle/         # Self-contained 11.1 MB upload package + kaggle_train_full.py
│   └── sirps.db               # Relational SQLite database backing the full-stack website
├── results/
│   ├── sirps_outputs/         # Kaggle CSVs, statistical inference tables, 1,000-random test, PNG figures
│   ├── pilot_inspection/      # Local audit HTML & QA plots
│   └── SIRPS_Final_Research_Report.html
├── scripts/
│   ├── run_website.py         # Launches SQLite-backed web app (http://127.0.0.1:8000)
│   ├── kaggle_train_full.py   # Full walk-forward training, Experiment A/A'/B/C/P & 2026 holdout
│   ├── compute_statistical_inference.py # HAC DM, block bootstrap, 1000-random benchmark & sensitivity
│   └── generate_final_report.py # RF Experiment P check + 4 charts + final HTML report
├── src/sirps/
│   ├── common/                # Paths & config loaders
│   ├── data/                  # Corporate actions, adjusted prices, PIT fundamentals, BRSR ESG
│   ├── features/              # Technical, fundamental, ESG builders, PIT joins & targets
│   ├── regime/                # Causal market regime classifier
│   ├── modeling/              # Purged walk-forward splits & baselines
│   ├── pipeline.py            # End-to-end 21-company dataset + Kaggle bundle builder
│   └── web/                   # SQLite DB seeder (db.py) & REST API/simulator (server.py)
├── web/                       # Multi-view HTML/CSS/JS frontend (Webflow-inspired + Light/Dark UI)
├── tests/                     # Real-world QA/leakage suite & full-stack web API/DB tests
└── app.py                     # Legacy Streamlit prototype entrypoint (superseded by scripts/run_website.py)
```
