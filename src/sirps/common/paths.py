"""Central paths for the SIRPS real-world pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_SHARED_DIR = RAW_DIR / "shared"
RAW_PILOT_DIR = RAW_DIR / "pilot"
RAW_UNIVERSE_DIR = RAW_DIR / "universe"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SERVING_DIR = DATA_DIR / "serving"
KAGGLE_DIR = DATA_DIR / "kaggle_bundle"
RESULTS_DIR = PROJECT_ROOT / "results"
INSPECTION_DIR = RESULTS_DIR / "pilot_inspection"


def get_raw_company_dir(sym: str) -> Path:
    """Resolve raw folder for either blueprint pilot or expanded universe company."""
    p_pilot = RAW_PILOT_DIR / sym
    if p_pilot.exists():
        return p_pilot
    return RAW_UNIVERSE_DIR / sym

def ensure_dirs() -> None:
    """Create pipeline output directories if absent."""
    for d in (INTERIM_DIR, PROCESSED_DIR, SERVING_DIR, KAGGLE_DIR, INSPECTION_DIR):
        d.mkdir(parents=True, exist_ok=True)
