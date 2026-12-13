"""Launch the SIRPS Full-Stack Web Application (HTML/CSS/JS + SQLite + REST API)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sirps.web.db import DB_PATH, build_database
from sirps.web.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SIRPS Web Application")
    default_host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    default_port = os.getenv("PORT") or os.getenv("SIRPS_PORT", "8000")
    parser.add_argument("--host", default=os.getenv("SIRPS_HOST", default_host))
    parser.add_argument("--port", type=int, default=int(default_port))
    parser.add_argument("--refresh-db", action="store_true", help="Force re-seed SQLite research tables")
    args = parser.parse_args()

    info = build_database(DB_PATH, force_refresh=args.refresh_db)
    print(f"Database ready ({info['status']}): {info['counts']}")
    run_server(host=args.host, port=args.port, db_path=DB_PATH)


if __name__ == "__main__":
    main()
