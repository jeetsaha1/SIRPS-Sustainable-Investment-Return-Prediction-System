"""SQLite database schema, real-world dataset seeder, and query layer for SIRPS Web App."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from sirps.common.paths import INTERIM_DIR, PROCESSED_DIR, RESULTS_DIR

DB_PATH = Path(__file__).resolve().parents[3] / "data" / "sirps.db"
SIRPS_OUT_DIR = RESULTS_DIR / "sirps_outputs"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create research + persistent user tables if missing."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS companies (
            company_id TEXT PRIMARY KEY,
            name TEXT,
            isin TEXT,
            nse_symbol TEXT,
            sector TEXT,
            sub_sector TEXT,
            universe_group TEXT,
            eligibility_status TEXT,
            eligibility_evidence TEXT,
            entry_date TEXT,
            adtv_252d_median_cr REAL,
            latest_date TEXT,
            latest_close REAL,
            latest_adj_close REAL,
            market_cap_cr REAL,
            ret_21d REAL,
            ret_63d REAL,
            ret_126d REAL,
            vol_63d REAL,
            beta_126d REAL,
            rsi_14 REAL,
            rev_growth_yoy REAL,
            net_margin REAL,
            roe REAL,
            debt_to_equity REAL,
            book_to_price REAL,
            earnings_yield REAL,
            has_esg INTEGER,
            esg_fiscal_year TEXT,
            esg_coverage_ratio REAL,
            esg_renewable_share REAL,
            esg_energy_intensity REAL,
            esg_emissions_intensity REAL,
            esg_water_intensity REAL,
            esg_waste_recovery_rate REAL,
            esg_ltifr REAL,
            esg_women_workforce_pct REAL,
            esg_independent_directors_pct REAL
        );

        CREATE TABLE IF NOT EXISTS prices_daily (
            company_id TEXT NOT NULL,
            date TEXT NOT NULL,
            close REAL,
            adj_close REAL,
            volume REAL,
            adj_ret_1d REAL,
            market_cap_cr_pit REAL,
            PRIMARY KEY (company_id, date)
        );
        CREATE INDEX IF NOT EXISTS idx_prices_sym_date ON prices_daily(company_id, date);

        CREATE TABLE IF NOT EXISTS market_regime_daily (
            date TEXT PRIMARY KEY,
            nifty_close REAL,
            nifty_tri_close REAL,
            ma50 REAL,
            ma200 REAL,
            drawdown_252 REAL,
            raw_regime TEXT,
            confirmed_regime TEXT,
            regime_code INTEGER,
            india_vix REAL,
            rbi_91d_tbill_pct REAL,
            pe REAL,
            pb REAL
        );

        CREATE TABLE IF NOT EXISTS fundamentals_quarterly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT NOT NULL,
            period_end TEXT NOT NULL,
            basis TEXT,
            revenue_cr REAL,
            operating_profit_cr REAL,
            pbt_cr REAL,
            net_profit_cr REAL,
            eps_inr REAL,
            filed_timestamp TEXT,
            available_date TEXT,
            source TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_fund_sym ON fundamentals_quarterly(company_id, period_end);

        CREATE TABLE IF NOT EXISTS esg_facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT NOT NULL,
            fiscal_year TEXT NOT NULL,
            indicator_id TEXT NOT NULL,
            value REAL,
            unit_raw TEXT,
            unit_std TEXT,
            status TEXT,
            source_doc TEXT,
            page TEXT,
            filed_timestamp TEXT,
            available_date TEXT,
            entered_by TEXT,
            verified_by TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_esg_sym ON esg_facts(company_id, fiscal_year);

        CREATE TABLE IF NOT EXISTS oos_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT NOT NULL,
            date TEXT NOT NULL,
            entry_date TEXT,
            target_end_date TEXT,
            regime TEXT,
            has_esg INTEGER,
            y_excess REAL,
            y_abs REAL,
            tri_log_ret_63d REAL,
            model TEXT NOT NULL,
            fold TEXT,
            is_holdout INTEGER,
            yhat REAL,
            q80_halfwidth REAL,
            pred_p10 REAL,
            pred_p90 REAL
        );
        CREATE INDEX IF NOT EXISTS idx_oos_mod_dt ON oos_predictions(model, date);
        CREATE INDEX IF NOT EXISTS idx_oos_sym_mod ON oos_predictions(company_id, model, date);

        CREATE TABLE IF NOT EXISTS research_tables (
            table_name TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        -- Persistent interactive user tables (preserved across data refreshes)
        CREATE TABLE IF NOT EXISTS watchlist_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id TEXT NOT NULL UNIQUE,
            conviction TEXT NOT NULL DEFAULT 'Medium',
            target_weight REAL DEFAULT 10.0,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS saved_portfolios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            model_name TEXT NOT NULL,
            top_k INTEGER NOT NULL,
            cost_bps REAL NOT NULL,
            min_esg_cov REAL NOT NULL,
            cagr_net REAL,
            cagr_tri REAL,
            sharpe_net REAL,
            sortino_net REAL,
            max_drawdown REAL,
            mean_63d_spread REAL,
            n_quarters INTEGER,
            curve_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    existing_esg_cols = {r[1] for r in conn.execute("PRAGMA table_info(esg_facts)").fetchall()}
    for col_name in ("entered_by", "verified_by"):
        if col_name not in existing_esg_cols:
            conn.execute(f"ALTER TABLE esg_facts ADD COLUMN {col_name} TEXT")
    conn.commit()


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def build_database(db_path: Path = DB_PATH, force_refresh: bool = False) -> dict[str, Any]:
    """Populate SQLite DB from verified SIRPS interim/processed/Kaggle datasets."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    ensure_schema(conn)

    cur = conn.execute("SELECT value FROM metadata WHERE key='seed_version'")
    row = cur.fetchone()
    if row and row["value"] == "v2_21co" and not force_refresh:
        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("companies", "prices_daily", "market_regime_daily", "fundamentals_quarterly", "esg_facts", "oos_predictions", "watchlist_items", "saved_portfolios")
        }
        conn.close()
        return {"status": "existing", "db_path": str(db_path), "counts": counts}

    # Load verified datasets
    cm = _clean_df(pd.read_parquet(PROCESSED_DIR / "company_master.parquet"))
    lf = _clean_df(pd.read_parquet(PROCESSED_DIR / "latest_features.parquet"))
    px = _clean_df(pd.read_parquet(INTERIM_DIR / "prices_daily.parquet"))
    mkt = _clean_df(pd.read_parquet(INTERIM_DIR / "market_daily.parquet"))
    reg = _clean_df(pd.read_parquet(PROCESSED_DIR / "regime_daily.parquet"))
    fq = _clean_df(pd.read_parquet(INTERIM_DIR / "fundamentals_quarterly_pit.parquet"))
    esg = _clean_df(pd.read_parquet(INTERIM_DIR / "esg_facts.parquet"))
    oos = _clean_df(pd.read_parquet(SIRPS_OUT_DIR / "oos_predictions.parquet"))

    merged_co = cm.merge(
        lf[
            [
                "company_id", "date", "close", "adj_close", "market_cap_cr_pit",
                "ret_21d", "ret_63d", "ret_126d", "vol_63d", "beta_126d", "rsi_14",
                "rev_growth_yoy", "net_margin", "roe", "debt_to_equity",
                "book_to_price", "earnings_yield", "has_esg", "esg_fiscal_year",
                "esg_coverage_ratio", "esg_renewable_share", "esg_energy_intensity",
                "esg_emissions_intensity", "esg_water_intensity", "esg_waste_recovery_rate",
                "esg_ltifr", "esg_women_workforce_pct", "esg_independent_directors_pct",
            ]
        ],
        on="company_id",
        how="left",
    )
    merged_co = merged_co.rename(columns={"date": "latest_date", "close": "latest_close", "adj_close": "latest_adj_close", "market_cap_cr_pit": "market_cap_cr"})
    merged_co["has_esg"] = merged_co["has_esg"].fillna(False).astype(int)

    with conn:
        for tbl in ("companies", "prices_daily", "market_regime_daily", "fundamentals_quarterly", "esg_facts", "oos_predictions", "research_tables"):
            conn.execute(f"DELETE FROM {tbl}")

        co_cols = [
            "company_id", "name", "isin", "nse_symbol", "sector", "sub_sector",
            "universe_group", "eligibility_status", "eligibility_evidence", "entry_date",
            "adtv_252d_median_cr", "latest_date", "latest_close", "latest_adj_close",
            "market_cap_cr", "ret_21d", "ret_63d", "ret_126d", "vol_63d", "beta_126d",
            "rsi_14", "rev_growth_yoy", "net_margin", "roe", "debt_to_equity",
            "book_to_price", "earnings_yield", "has_esg", "esg_fiscal_year",
            "esg_coverage_ratio", "esg_renewable_share", "esg_energy_intensity",
            "esg_emissions_intensity", "esg_water_intensity", "esg_waste_recovery_rate",
            "esg_ltifr", "esg_women_workforce_pct", "esg_independent_directors_pct",
        ]
        merged_co[co_cols].to_sql("companies", conn, if_exists="append", index=False)

        px[["company_id", "date", "close", "adj_close", "volume", "adj_ret_1d", "market_cap_cr_pit"]].to_sql("prices_daily", conn, if_exists="append", index=False)

        mr = reg.merge(mkt[["date", "nifty_tri_close", "india_vix", "rbi_91d_tbill_pct", "pe", "pb"]], on="date", how="left")
        mr = mr.rename(columns={"close": "nifty_close"})
        mr[["date", "nifty_close", "nifty_tri_close", "ma50", "ma200", "drawdown_252", "raw_regime", "confirmed_regime", "regime_code", "india_vix", "rbi_91d_tbill_pct", "pe", "pb"]].to_sql(
            "market_regime_daily", conn, if_exists="append", index=False
        )

        fq[["company_id", "period_end", "basis", "revenue_cr", "operating_profit_cr", "pbt_cr", "net_profit_cr", "eps_inr", "filed_timestamp", "available_date", "source"]].to_sql(
            "fundamentals_quarterly", conn, if_exists="append", index=False
        )

        esg[["company_id", "fiscal_year", "indicator_id", "value", "unit_raw", "unit_std", "status", "source_doc", "page", "filed_timestamp", "available_date", "entered_by", "verified_by"]].to_sql(
            "esg_facts", conn, if_exists="append", index=False
        )

        oos_sub = oos.copy()
        oos_sub["has_esg"] = oos_sub["has_esg"].fillna(False).astype(int)
        oos_sub["is_holdout"] = oos_sub["is_holdout"].fillna(False).astype(int)
        oos_sub[
            ["company_id", "date", "entry_date", "target_end_date", "regime", "has_esg", "y_excess", "y_abs", "tri_log_ret_63d", "model", "fold", "is_holdout", "yhat", "q80_halfwidth", "pred_p10", "pred_p90"]
        ].to_sql("oos_predictions", conn, if_exists="append", index=False)

        # Store structured Kaggle research CSV outputs in research_tables
        now_str = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        csv_map = {
            "exp_a_metrics": SIRPS_OUT_DIR / "exp_a_metrics.csv",
            "exp_ab_comparison": SIRPS_OUT_DIR / "exp_ab_comparison.csv",
            "exp_c_regime_metrics": SIRPS_OUT_DIR / "exp_c_regime_metrics.csv",
            "holdout_2026_metrics": SIRPS_OUT_DIR / "holdout_2026_metrics.csv",
            "backtest_summary": SIRPS_OUT_DIR / "backtest_summary.csv",
            "backtest_equity_curve": SIRPS_OUT_DIR / "backtest_equity_curve.csv",
            "feature_importance": SIRPS_OUT_DIR / "feature_importance.csv",
            "exp_p_placebo_xgb": SIRPS_OUT_DIR / "exp_p_placebo.csv",
            "exp_p_placebo_rf": SIRPS_OUT_DIR / "exp_p_placebo_rf.csv",
            "statistical_inference": SIRPS_OUT_DIR / "statistical_inference.csv",
            "random_benchmark_test": SIRPS_OUT_DIR / "random_benchmark_test.csv",
            "portfolio_sensitivity": SIRPS_OUT_DIR / "portfolio_sensitivity.csv",
            "conformal_coverage_report": SIRPS_OUT_DIR / "conformal_coverage_report.csv",
            "regime_stratified_metrics": SIRPS_OUT_DIR / "regime_stratified_metrics.csv",
        }
        for tname, path in csv_map.items():
            if path.exists():
                df_t = _clean_df(pd.read_csv(path))
                records = json.loads(df_t.to_json(orient="records"))
                conn.execute(
                    "INSERT INTO research_tables(table_name, payload_json, updated_at) VALUES (?, ?, ?)",
                    (tname, json.dumps(records), now_str),
                )

        mc_path = SIRPS_OUT_DIR / "model_cards.json"
        if mc_path.exists():
            conn.execute(
                "INSERT INTO research_tables(table_name, payload_json, updated_at) VALUES (?, ?, ?)",
                ("model_cards", mc_path.read_text(encoding="utf-8"), now_str),
            )

        esg_src_summary = {
            "total_facts": int(len(esg)),
            "companies_with_facts": int(esg["company_id"].nunique()),
            "by_status": {str(k): int(v) for k, v in esg["status"].fillna("UNKNOWN").value_counts().items()},
            "by_verification": {str(k): int(v) for k, v in esg["verified_by"].fillna("UNKNOWN").value_counts().items()},
            "xbrl_xml_rows": int(esg["source_doc"].fillna("").str.contains(r"\.xml", case=False, regex=True).sum()),
            "annual_report_pdf_rows": int(esg["source_doc"].fillna("").str.contains(r"\.pdf", case=False, regex=True).sum()),
        }
        conn.execute(
            "INSERT INTO research_tables(table_name, payload_json, updated_at) VALUES (?, ?, ?)",
            ("esg_source_summary", json.dumps(esg_src_summary), now_str),
        )

        # Seed 3 starter watchlist items ONLY if user hasn't created any yet
        if conn.execute("SELECT COUNT(*) FROM watchlist_items").fetchone()[0] == 0:
            starter = [
                ("TATAPOWER", "High", 35.0, "Core integrated utility anchor with 5-year BRSR + CG coverage", now_str),
                ("BORORENEW", "Medium", 35.0, "High energy/glass intensity turnaround; clean BRSR FY23-FY26 disclosures", now_str),
                ("NTPCGREEN", "High", 30.0, "2024 pure-play PSU renewable listing; strong balance-sheet backing", now_str),
            ]
            conn.executemany(
                "INSERT INTO watchlist_items(company_id, conviction, target_weight, notes, created_at) VALUES (?, ?, ?, ?, ?)",
                starter,
            )

        conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('seed_version', 'v2_21co')")
        conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('seeded_at', ?)", (now_str,))

    counts = {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("companies", "prices_daily", "market_regime_daily", "fundamentals_quarterly", "esg_facts", "oos_predictions", "watchlist_items", "saved_portfolios")
    }
    conn.close()
    return {"status": "rebuilt", "db_path": str(db_path), "counts": counts}
