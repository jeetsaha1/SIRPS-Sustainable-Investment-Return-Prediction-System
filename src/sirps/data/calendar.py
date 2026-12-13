"""NSE trading-session calendar utilities (Section 7)."""

from typing import List, Optional
import bisect
import pandas as pd

from sirps.common.paths import RAW_SHARED_DIR, INTERIM_DIR
from sirps.common.schemas import save_dual


def build_trading_calendar() -> pd.DataFrame:
    """Clean and save the authoritative NSE trading calendar."""
    df = pd.read_csv(RAW_SHARED_DIR / "nse_trading_calendar.csv")
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df["trading_day_index"] = range(len(df))
    save_dual(df, INTERIM_DIR / "trading_calendar")
    return df


class TradingCalendar:
    """Fast lookup helper for trading-day offsets and PIT availability."""

    def __init__(self, dates: List[str]) -> None:
        self.dates = sorted(set(dates))
        self.index_by_date = {d: i for i, d in enumerate(self.dates)}

    @classmethod
    def load(cls) -> "TradingCalendar":
        p = INTERIM_DIR / "trading_calendar.parquet"
        df = pd.read_parquet(p) if p.exists() else build_trading_calendar()
        return cls(df["date"].tolist())

    def next_trading_day(self, date_str: Optional[str], buffer_days: int = 1) -> Optional[str]:
        """Return the trading day >= buffer_days strictly after date_str."""
        if not date_str or pd.isna(date_str):
            return None
        d_only = pd.to_datetime(str(date_str).split()[0], errors="coerce")
        if pd.isna(d_only):
            return None
        d_iso = d_only.strftime("%Y-%m-%d")
        pos = bisect.bisect_right(self.dates, d_iso) + (buffer_days - 1)
        return self.dates[pos] if 0 <= pos < len(self.dates) else None

    def shift(self, date_str: str, offset: int) -> Optional[str]:
        """Shift date_str by offset trading sessions."""
        idx = self.index_by_date.get(date_str)
        if idx is None:
            return None
        tgt = idx + offset
        return self.dates[tgt] if 0 <= tgt < len(self.dates) else None
