"""Automated tests for SIRPS SQLite DB seeding, REST API endpoints, live simulator, and frontend assets."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sirps.web.db import build_database  # noqa: E402
from sirps.web.server import SIRPSHandler  # noqa: E402


class _MockSocket:
    """In-memory socket harness for exercising BaseHTTPRequestHandler without opening TCP ports."""

    def __init__(self, raw_request: bytes):
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes):
        self._wfile.write(data)

    def raw_response(self) -> bytes:
        return self._wfile.getvalue()


@pytest.fixture(scope="module")
def seeded_db(tmp_path_factory) -> Path:
    db_file = tmp_path_factory.mktemp("sirps_web") / "test_sirps.db"
    info = build_database(db_file, force_refresh=True)
    assert info["counts"]["companies"] == 21
    assert info["counts"]["market_regime_daily"] == 3204
    assert info["counts"]["esg_facts"] == 576
    assert info["counts"]["oos_predictions"] >= 15000
    return db_file


def _call_handler(db_file: Path, method: str, path: str, body: dict | None = None):
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    if body is not None:
        headers += f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
    headers += "\r\n"
    sock = _MockSocket(headers.encode("utf-8") + payload)
    SIRPSHandler.db_path = db_file
    SIRPSHandler(sock, ("127.0.0.1", 0), None)
    raw = sock.raw_response()
    head_bytes, body_bytes = raw.split(b"\r\n\r\n", 1)
    head_lines = head_bytes.decode("utf-8").split("\r\n")
    status = int(head_lines[0].split()[1])
    is_json = any("application/json" in ln.lower() for ln in head_lines[1:])
    text = body_bytes.decode("utf-8")
    return status, (json.loads(text) if is_json else text)


def test_static_frontend_assets(seeded_db: Path):
    for asset in ("/", "/styles.css", "/charts.js", "/app.js"):
        st, body = _call_handler(seeded_db, "GET", asset)
        assert st == 200
        assert len(body) > 500


def test_core_read_endpoints(seeded_db: Path):
    st, hz = _call_handler(seeded_db, "GET", "/healthz")
    assert st == 200 and hz["status"] == "ok"

    st, ov = _call_handler(seeded_db, "GET", "/api/overview")
    assert st == 200
    assert ov["counts"]["companies"] == 21
    assert ov["latest_market"]["date"] == "2026-12-11"
    assert ov["latest_market"]["confirmed_regime"] in ("Bull", "Neutral", "Bear")

    st, scr = _call_handler(seeded_db, "GET", "/api/screener?q=SOLAR")
    assert st == 200
    assert scr["total"] >= 2
    assert isinstance(scr["companies"][0].get("spark"), list) and len(scr["companies"][0]["spark"]) >= 5

    st, co = _call_handler(seeded_db, "GET", "/api/company/BORORENEW")
    assert st == 200
    assert co["company"]["company_id"] == "BORORENEW"
    assert len(co["prices"]) > 100
    assert len(co["esg_facts"]) > 5
    assert "verified_by" in co["esg_facts"][0] and "source_doc" in co["esg_facts"][0]
    assert len(co["reliability_by_model"]) >= 2
    assert any(p.get("pred_error") is not None and "in_ci_80" in p for p in co["predictions"])

    st, reg = _call_handler(seeded_db, "GET", "/api/regimes?days=300")
    assert st == 200
    assert len(reg["series"]) == 300

    st, res = _call_handler(seeded_db, "GET", "/api/research")
    assert st == 200
    for key in ("exp_a_metrics", "exp_ab_comparison", "holdout_2026_metrics", "exp_p_placebo_rf", "conformal_coverage_report", "statistical_inference", "random_benchmark_test", "portfolio_sensitivity", "model_cards", "esg_source_summary"):
        assert key in res and len(res[key]) > 0


def test_watchlist_and_portfolio_simulation_persistence(seeded_db: Path):
    st, saved = _call_handler(
        seeded_db,
        "POST",
        "/api/watchlist",
        body={"company_id": "WAAREEENER", "conviction": "High", "target_weight": 25, "notes": "Solar module leader"},
    )
    assert st == 200 and saved["status"] == "saved"

    st, wlist = _call_handler(seeded_db, "GET", "/api/watchlist")
    assert any(it["company_id"] == "WAAREEENER" and it["conviction"] == "High" for it in wlist["items"])

    waaree_id = next(it["id"] for it in wlist["items"] if it["company_id"] == "WAAREEENER")
    st, _ = _call_handler(seeded_db, "DELETE", f"/api/watchlist/{waaree_id}")
    assert st == 200

    st, sim = _call_handler(
        seeded_db,
        "POST",
        "/api/simulate",
        body={"model_name": "A_RandomForest", "top_k": 5, "cost_bps": 30.0, "include_holdout": False, "min_esg_cov": 0.0, "save_name": "Pytest Top5 30bps"},
    )
    assert st == 200
    assert sim["metrics"]["n_quarters"] == 27
    assert "saved_id" in sim and len(sim["curve"]) == 27

    st, ports = _call_handler(seeded_db, "GET", "/api/portfolios")
    assert any(p["id"] == sim["saved_id"] and p["top_k"] == 5 for p in ports["portfolios"])

    st, _ = _call_handler(seeded_db, "DELETE", f"/api/portfolios/{sim['saved_id']}")
    assert st == 200
