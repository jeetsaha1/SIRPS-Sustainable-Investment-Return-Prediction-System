"""Real-world table schema specifications and validation helpers (Appendix A)."""

from typing import Dict, List
import pandas as pd

REQUIRED_COLUMNS: Dict[str, List[str]] = {
    "company_master": [
        "company_id", "name", "isin", "nse_symbol", "sector", "sub_sector",
        "universe_group", "eligibility_status", "eligibility_evidence",
        "entry_date", "exit_date",
    ],
    "prices_daily": [
        "company_id", "date", "open", "high", "low", "close",
        "adj_close", "volume", "traded_value_inr", "source", "ingest_date",
    ],
    "fundamentals_pit": [
        "company_id", "period_end", "period_type", "basis",
        "filed_timestamp", "available_date", "source",
    ],
    "esg_facts": [
        "company_id", "fiscal_year", "indicator_id", "value", "unit_raw",
        "unit_std", "status", "source_doc", "page", "filed_timestamp",
        "available_date", "restated_flag", "entered_by", "verified_by",
    ],
    "regime_daily": [
        "date", "close", "ma50", "ma200", "drawdown_252",
        "raw_regime", "confirmed_regime",
    ],
    "model_dataset": [
        "company_id", "date", "entry_date", "target_end_date",
        "y_excess", "y_abs", "regime", "has_esg", "esg_available_date",
    ],
}

def validate_columns(df: pd.DataFrame, table_name: str) -> None:
    """Verify all required columns exist in a real-world table."""
    req = REQUIRED_COLUMNS[table_name]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Table '{table_name}' missing required columns: {missing}")

def save_dual(df: pd.DataFrame, path_no_ext) -> None:
    """Save both Parquet (for Kaggle/ML) and CSV (for direct human inspection)."""
    from pathlib import Path
    p = Path(path_no_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p.with_suffix(".parquet"), index=False)
    df.to_csv(p.with_suffix(".csv"), index=False)
