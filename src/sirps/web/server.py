"""SIRPS Full-Stack HTTP Server & REST API backed by SQLite (data/sirps.db)."""

from __future__ import annotations

import json
import math
import mimetypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from sirps.web.db import DB_PATH, build_database, get_connection

WEB_DIR = Path(__file__).resolve().parents[3] / "web"


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _rows_to_dicts(rows) -> list[dict[str, Any]]:
    return [_sanitize_json(dict(r)) for r in rows]


def _simulate_strategy(
    conn,
    model_name: str = "A_RandomForest",
    top_k: int = 5,
    cost_bps: float = 30.0,
    include_holdout: bool = False,
    min_esg_cov: float = 0.0,
) -> dict[str, Any]:
    """Run live cost-aware quarterly cohort simulation directly from SQLite oos_predictions."""
    hold_clause = "" if include_holdout else "AND o.is_holdout = 0"
    esg_clause = "AND COALESCE(c.esg_coverage_ratio, 0) >= ?" if min_esg_cov > 0 else ""
    params: list[Any] = [model_name]
    if min_esg_cov > 0:
        params.append(float(min_esg_cov))

    sql = f"""
        SELECT o.date, o.company_id, o.regime, o.y_abs, o.y_excess, o.tri_log_ret_63d, o.yhat, o.is_holdout,
               COALESCE(m.rbi_91d_tbill_pct, 6.5) AS rf_pct
        FROM oos_predictions o
        JOIN companies c ON o.company_id = c.company_id
        LEFT JOIN market_regime_daily m ON o.date = m.date
        WHERE o.model = ? {hold_clause} {esg_clause}
        ORDER BY o.date ASC, o.company_id ASC
    """
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return {"error": f"No predictions found matching model={model_name} and esg_cov>={min_esg_cov}"}

    df = pd.DataFrame([dict(r) for r in rows])
    tc = 2.0 * (float(cost_bps) / 10000.0)
    k = max(1, int(top_k))

    cohorts = []
    for dt, grp in df.groupby("date", sort=True):
        if len(grp) < max(3, min(k, len(grp))):
            continue
        k_eff = min(k, len(grp))
        top = grp.nlargest(k_eff, "yhat")
        bot = grp.nsmallest(k_eff, "yhat")
        ew_ret = float(np.mean(np.expm1(grp["y_abs"].values)))
        top_gross = float(np.mean(np.expm1(top["y_abs"].values)))
        bot_gross = float(np.mean(np.expm1(bot["y_abs"].values)))
        tri_ret = float(np.expm1(grp["tri_log_ret_63d"].iloc[0]))
        top_net = top_gross - tc
        rf_63d = (float(grp["rf_pct"].iloc[0]) / 100.0) * (63.0 / 252.0)
        cohorts.append({
            "date": str(dt),
            "regime": str(grp["regime"].iloc[0]),
            "n_stocks": int(len(grp)),
            "k_eff": int(k_eff),
            "top_gross_63d": top_gross,
            "top_net_63d": top_net,
            "ew_universe_63d": ew_ret,
            "nifty_tri_63d": tri_ret,
            "spread_63d": top_gross - bot_gross,
            "rf_63d": rf_63d,
            "top_picks": top["company_id"].tolist(),
        })

    if not cohorts:
        return {"error": "Insufficient cross-sectional stocks on cohorts for selected parameters."}

    cdf = pd.DataFrame(cohorts)
    q_cdf = cdf.iloc[::13].copy().reset_index(drop=True)
    for col, nav_col in [("top_net_63d", "nav_top_net"), ("ew_universe_63d", "nav_ew"), ("nifty_tri_63d", "nav_tri")]:
        q_cdf[nav_col] = (1.0 + q_cdf[col]).cumprod()

    n_q = len(q_cdf)
    ex_net = q_cdf["top_net_63d"] - q_cdf["rf_63d"]
    cagr_net = float(q_cdf["nav_top_net"].iloc[-1] ** (4.0 / n_q) - 1.0) if (n_q > 0 and q_cdf["nav_top_net"].iloc[-1] > 0) else None
    cagr_tri = float(q_cdf["nav_tri"].iloc[-1] ** (4.0 / n_q) - 1.0) if (n_q > 0 and q_cdf["nav_tri"].iloc[-1] > 0) else None
    cagr_ew = float(q_cdf["nav_ew"].iloc[-1] ** (4.0 / n_q) - 1.0) if (n_q > 0 and q_cdf["nav_ew"].iloc[-1] > 0) else None
    ann_vol = float(q_cdf["top_net_63d"].std(ddof=1) * np.sqrt(4.0)) if n_q > 1 else None
    sharpe = float((ex_net.mean() / ex_net.std(ddof=1)) * np.sqrt(4.0)) if (n_q > 1 and ex_net.std(ddof=1) > 1e-12) else None
    dd_std = float(np.sqrt(np.mean(np.minimum(ex_net, 0.0) ** 2)))
    sortino = float((ex_net.mean() / dd_std) * np.sqrt(4.0)) if dd_std > 1e-12 else None
    roll_max = q_cdf["nav_top_net"].cummax()
    max_dd = float(((q_cdf["nav_top_net"] / roll_max) - 1.0).min())

    return _sanitize_json({
        "params": {
            "model_name": model_name,
            "top_k": k,
            "cost_bps": float(cost_bps),
            "include_holdout": bool(include_holdout),
            "min_esg_cov": float(min_esg_cov),
        },
        "metrics": {
            "overlapping_cohorts": int(len(cdf)),
            "n_quarters": int(n_q),
            "cagr_net": cagr_net,
            "cagr_tri": cagr_tri,
            "cagr_ew": cagr_ew,
            "ann_vol": ann_vol,
            "sharpe_net": sharpe,
            "sortino_net": sortino,
            "max_drawdown": max_dd,
            "mean_63d_top_net": float(q_cdf["top_net_63d"].mean()),
            "mean_63d_tri": float(q_cdf["nifty_tri_63d"].mean()),
            "mean_63d_spread": float(cdf["spread_63d"].mean()),
            "final_nav_top": float(q_cdf["nav_top_net"].iloc[-1]),
            "final_nav_tri": float(q_cdf["nav_tri"].iloc[-1]),
            "final_nav_ew": float(q_cdf["nav_ew"].iloc[-1]),
        },
        "curve": q_cdf[["date", "regime", "nav_top_net", "nav_ew", "nav_tri", "top_net_63d", "nifty_tri_63d", "top_picks"]].to_dict(orient="records"),
    })


class SIRPSHandler(BaseHTTPRequestHandler):
    db_path: Path = DB_PATH

    def log_message(self, format: str, *args) -> None:
        # Suppress noisy per-asset stdout logs while preserving error diagnostics
        if args and len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(_sanitize_json(payload), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        target = (WEB_DIR / rel_path.lstrip("/")).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self._send_json({"error": "Not found"}, status=404)
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/healthz":
            self._send_json({"status": "ok"})
            return

        if not path.startswith("/api/"):
            rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            self._serve_static(rel)
            return

        conn = get_connection(self.db_path)
        try:
            if path == "/api/overview":
                latest_mkt = conn.execute("SELECT * FROM market_regime_daily ORDER BY date DESC LIMIT 1").fetchone()
                co_count = conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
                esg_co_count = conn.execute("SELECT COUNT(*) FROM companies WHERE has_esg = 1").fetchone()[0]
                esg_fact_cnt = conn.execute("SELECT COUNT(*) FROM esg_facts WHERE status='VALUE'").fetchone()[0]
                watch_cnt = conn.execute("SELECT COUNT(*) FROM watchlist_items").fetchone()[0]
                port_cnt = conn.execute("SELECT COUNT(*) FROM saved_portfolios").fetchone()[0]
                reg_counts = _rows_to_dicts(
                    conn.execute("SELECT confirmed_regime AS regime, COUNT(*) AS days FROM market_regime_daily GROUP BY confirmed_regime").fetchall()
                )
                leaders = _rows_to_dicts(
                    conn.execute(
                        """SELECT company_id, name, sub_sector, latest_adj_close, market_cap_cr, ret_63d, roe, esg_coverage_ratio, esg_waste_recovery_rate
                           FROM companies ORDER BY COALESCE(ret_63d, -999) DESC LIMIT 6"""
                    ).fetchall()
                )
                esg_leaders = _rows_to_dicts(
                    conn.execute(
                        """SELECT company_id, name, sub_sector, esg_fiscal_year, esg_coverage_ratio, esg_renewable_share, esg_waste_recovery_rate, roe
                           FROM companies WHERE has_esg=1 ORDER BY esg_coverage_ratio DESC, COALESCE(esg_renewable_share, 0) DESC LIMIT 6"""
                    ).fetchall()
                )
                # Latest cohort model top picks (prefer A_XGBoost if present, else A_RandomForest)
                lead_mod = "A_XGBoost" if conn.execute("SELECT 1 FROM oos_predictions WHERE model='A_XGBoost' LIMIT 1").fetchone() else "A_RandomForest"
                latest_pred_dt = conn.execute("SELECT MAX(date) FROM oos_predictions WHERE model=?", (lead_mod,)).fetchone()[0]
                top_xgb = _rows_to_dicts(
                    conn.execute(
                        """SELECT o.company_id, c.name, o.yhat, o.pred_p10, o.pred_p90, o.q80_halfwidth,
                                  o.y_excess, (o.y_excess - o.yhat) AS pred_error, o.regime
                           FROM oos_predictions o JOIN companies c ON o.company_id=c.company_id
                           WHERE o.model=? AND o.date=? ORDER BY o.yhat DESC LIMIT 5""",
                        (lead_mod, latest_pred_dt),
                    ).fetchall()
                )
                self._send_json({
                    "latest_market": dict(latest_mkt) if latest_mkt else {},
                    "counts": {
                        "companies": co_count,
                        "esg_companies": esg_co_count,
                        "esg_facts": esg_fact_cnt,
                        "watchlist": watch_cnt,
                        "saved_portfolios": port_cnt,
                        "regime_days": sum(r["days"] for r in reg_counts),
                    },
                    "regime_distribution": reg_counts,
                    "momentum_leaders": leaders,
                    "esg_leaders": esg_leaders,
                    "lead_model": lead_mod,
                    "latest_xgb_cohort_date": latest_pred_dt,
                    "top_xgb_cohort": top_xgb,
                })
                return

            if path == "/api/screener":
                q = (qs.get("q", [""])[0] or "").strip().upper()
                min_cov = float(qs.get("min_esg_cov", ["0"])[0] or 0)
                group = (qs.get("group", ["ALL"])[0] or "ALL")
                sort_col = qs.get("sort", ["market_cap_cr"])[0]
                allowed_sort = {
                    "market_cap_cr", "latest_adj_close", "ret_63d", "ret_126d",
                    "roe", "book_to_price", "earnings_yield", "esg_coverage_ratio",
                    "esg_waste_recovery_rate", "vol_63d", "beta_126d", "company_id",
                }
                if sort_col not in allowed_sort:
                    sort_col = "market_cap_cr"
                order_dir = "ASC" if qs.get("dir", ["desc"])[0].lower() == "asc" else "DESC"

                conds = ["COALESCE(c.esg_coverage_ratio, 0) >= ?"]
                params: list[Any] = [min_cov]
                if q:
                    conds.append("(UPPER(c.company_id) LIKE ? OR UPPER(c.name) LIKE ? OR UPPER(c.sub_sector) LIKE ?)")
                    like = f"%{q}%"
                    params.extend([like, like, like])
                if group != "ALL":
                    conds.append("c.universe_group = ?")
                    params.append(group)
                if qs.get("watch_only", ["0"])[0] == "1":
                    conds.append("w.id IS NOT NULL")

                sql = f"""
                    SELECT c.*, (w.id IS NOT NULL) AS in_watchlist
                    FROM companies c
                    LEFT JOIN watchlist_items w ON c.company_id = w.company_id
                    WHERE {' AND '.join(conds)}
                    ORDER BY COALESCE(c.{sort_col}, -999999) {order_dir}, c.company_id ASC
                """
                rows = _rows_to_dicts(conn.execute(sql, params).fetchall())
                # Attach 6-month sampled price sparklines for visual showcase cards
                sp_rows = conn.execute(
                    """SELECT company_id, adj_close FROM (
                           SELECT company_id, adj_close,
                                  ROW_NUMBER() OVER (PARTITION BY company_id ORDER BY date DESC) AS rn
                           FROM prices_daily WHERE adj_close IS NOT NULL
                       ) WHERE rn <= 126 ORDER BY company_id ASC, rn DESC"""
                ).fetchall()
                sp_map: dict[str, list[float]] = {}
                for sr in sp_rows:
                    sp_map.setdefault(sr["company_id"], []).append(float(sr["adj_close"]))
                for r in rows:
                    pts = sp_map.get(r["company_id"], [])
                    r["spark"] = pts[::4] if len(pts) > 8 else pts
                self._send_json({"companies": rows, "total": len(rows)})
                return

            if path.startswith("/api/company/"):
                sym = path.split("/api/company/", 1)[1].strip("/").upper()
                co = conn.execute("SELECT * FROM companies WHERE company_id = ?", (sym,)).fetchone()
                if not co:
                    self._send_json({"error": f"Company '{sym}' not found"}, status=404)
                    return

                days = int(qs.get("days", ["1260"])[0] or 1260)
                px_rows = _rows_to_dicts(
                    conn.execute(
                        """SELECT p.date, p.close, p.adj_close, p.volume, p.market_cap_cr_pit,
                                  m.nifty_tri_close, m.confirmed_regime
                           FROM prices_daily p
                           LEFT JOIN market_regime_daily m ON p.date = m.date
                           WHERE p.company_id = ?
                           ORDER BY p.date DESC LIMIT ?""",
                        (sym, days),
                    ).fetchall()
                )[::-1]

                fund_rows = _rows_to_dicts(
                    conn.execute(
                        "SELECT * FROM fundamentals_quarterly WHERE company_id = ? ORDER BY period_end ASC",
                        (sym,),
                    ).fetchall()
                )
                esg_rows = _rows_to_dicts(
                    conn.execute(
                        "SELECT * FROM esg_facts WHERE company_id = ? ORDER BY fiscal_year DESC, indicator_id ASC",
                        (sym,),
                    ).fetchall()
                )
                oos_rows = _rows_to_dicts(
                    conn.execute(
                        """SELECT date, target_end_date, model, fold, is_holdout, regime,
                                  yhat, q80_halfwidth, pred_p10, pred_p90, y_excess, y_abs, tri_log_ret_63d
                           FROM oos_predictions
                           WHERE company_id = ?
                           ORDER BY date ASC, model ASC""",
                        (sym,),
                    ).fetchall()
                )
                rel_map: dict[str, dict[str, Any]] = {}
                for row in oos_rows:
                    mod = row["model"]
                    st = rel_map.setdefault(
                        mod,
                        {
                            "model": mod,
                            "n_obs": 0,
                            "errs": [],
                            "dirs": [],
                            "in_ci": [],
                            "halfwidths": [],
                        },
                    )
                    st["n_obs"] += 1
                    yh = row.get("yhat")
                    ya = row.get("y_excess")
                    p10 = row.get("pred_p10")
                    p90 = row.get("pred_p90")
                    hw = row.get("q80_halfwidth")
                    if yh is not None and ya is not None:
                        err = ya - yh
                        row["pred_error"] = err
                        row["abs_error"] = abs(err)
                        st["errs"].append(err)
                        st["dirs"].append(1.0 if ((yh >= 0 and ya >= 0) or (yh < 0 and ya < 0)) else 0.0)
                    else:
                        row["pred_error"] = None
                        row["abs_error"] = None
                    if p10 is not None and p90 is not None and ya is not None:
                        hit = 1.0 if (p10 <= ya <= p90) else 0.0
                        row["in_ci_80"] = bool(hit)
                        st["in_ci"].append(hit)
                    else:
                        row["in_ci_80"] = None
                    if hw is not None:
                        st["halfwidths"].append(hw)

                reliability_by_model = []
                for mod, st in sorted(rel_map.items()):
                    errs = st["errs"]
                    in_ci = st["in_ci"]
                    hws = st["halfwidths"]
                    dirs = st["dirs"]
                    reliability_by_model.append({
                        "model": mod,
                        "n_obs": st["n_obs"],
                        "n_matured": len(errs),
                        "rmse": float(math.sqrt(sum(e * e for e in errs) / len(errs))) if errs else None,
                        "mae": float(sum(abs(e) for e in errs) / len(errs)) if errs else None,
                        "mean_bias": float(sum(errs) / len(errs)) if errs else None,
                        "dir_acc": float(sum(dirs) / len(dirs)) if dirs else None,
                        "n_calibrated": len(in_ci),
                        "conformal_80_capture": float(sum(in_ci) / len(in_ci)) if in_ci else None,
                        "avg_halfwidth": float(sum(hws) / len(hws)) if hws else None,
                    })

                watch = conn.execute("SELECT * FROM watchlist_items WHERE company_id = ?", (sym,)).fetchone()
                all_ids = [r[0] for r in conn.execute("SELECT company_id FROM companies ORDER BY company_id").fetchall()]

                self._send_json({
                    "company": _sanitize_json(dict(co)),
                    "prices": px_rows,
                    "fundamentals": fund_rows,
                    "esg_facts": esg_rows,
                    "predictions": oos_rows,
                    "reliability_by_model": _sanitize_json(reliability_by_model),
                    "watchlist_item": dict(watch) if watch else None,
                    "universe_symbols": all_ids,
                })
                return

            if path == "/api/regimes":
                days = int(qs.get("days", ["1500"])[0] or 1500)
                rows = _rows_to_dicts(
                    conn.execute(
                        """SELECT date, nifty_close, nifty_tri_close, ma50, ma200, drawdown_252,
                                  confirmed_regime, india_vix, rbi_91d_tbill_pct, pe, pb
                           FROM market_regime_daily ORDER BY date DESC LIMIT ?""",
                        (days,),
                    ).fetchall()
                )[::-1]
                self._send_json({"series": rows})
                return

            if path == "/api/research":
                tbls = conn.execute("SELECT table_name, payload_json FROM research_tables").fetchall()
                out = {r["table_name"]: json.loads(r["payload_json"]) for r in tbls}
                # Add conformal coverage summary computed from oos_predictions
                cov = _rows_to_dicts(
                    conn.execute(
                        """SELECT model,
                                  COUNT(*) AS n_obs,
                                  AVG(CASE WHEN y_excess >= pred_p10 AND y_excess <= pred_p90 THEN 1.0 ELSE 0.0 END) AS emp_coverage,
                                  AVG(q80_halfwidth) AS avg_halfwidth
                           FROM oos_predictions
                           GROUP BY model ORDER BY model"""
                    ).fetchall()
                )
                out["conformal_coverage"] = cov
                self._send_json(out)
                return

            if path == "/api/watchlist":
                rows = _rows_to_dicts(
                    conn.execute(
                        """SELECT w.*, c.name, c.sub_sector, c.latest_adj_close, c.market_cap_cr,
                                  c.ret_63d, c.roe, c.esg_coverage_ratio, c.esg_waste_recovery_rate
                           FROM watchlist_items w
                           JOIN companies c ON w.company_id = c.company_id
                           ORDER BY w.target_weight DESC, w.created_at DESC"""
                    ).fetchall()
                )
                self._send_json({"items": rows})
                return

            if path == "/api/portfolios":
                rows = _rows_to_dicts(
                    conn.execute(
                        """SELECT id, name, model_name, top_k, cost_bps, min_esg_cov,
                                  cagr_net, cagr_tri, sharpe_net, sortino_net, max_drawdown,
                                  mean_63d_spread, n_quarters, curve_json, created_at
                           FROM saved_portfolios ORDER BY id DESC"""
                    ).fetchall()
                )
                for r in rows:
                    r["curve"] = json.loads(r.pop("curve_json"))
                self._send_json({"portfolios": rows})
                return

            self._send_json({"error": "Unknown endpoint"}, status=404)
        finally:
            conn.close()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        conn = get_connection(self.db_path)
        try:
            body = self._read_json_body()
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            if path == "/api/watchlist":
                sym = str(body.get("company_id", "")).strip().upper()
                if not sym:
                    self._send_json({"error": "company_id is required"}, status=400)
                    return
                exists = conn.execute("SELECT 1 FROM companies WHERE company_id = ?", (sym,)).fetchone()
                if not exists:
                    self._send_json({"error": f"Unknown company_id '{sym}'"}, status=404)
                    return
                conviction = str(body.get("conviction", "Medium"))
                if conviction not in ("High", "Medium", "Watch"):
                    conviction = "Medium"
                weight = float(body.get("target_weight", 10.0) or 10.0)
                notes = str(body.get("notes", "")).strip()[:500]
                with conn:
                    conn.execute(
                        """INSERT INTO watchlist_items(company_id, conviction, target_weight, notes, created_at)
                           VALUES (?, ?, ?, ?, ?)
                           ON CONFLICT(company_id) DO UPDATE SET
                             conviction=excluded.conviction,
                             target_weight=excluded.target_weight,
                             notes=excluded.notes""",
                        (sym, conviction, weight, notes, now_str),
                    )
                item = conn.execute("SELECT * FROM watchlist_items WHERE company_id = ?", (sym,)).fetchone()
                self._send_json({"status": "saved", "item": dict(item)})
                return

            if path == "/api/simulate":
                model_name = str(body.get("model_name", "A_RandomForest"))
                top_k = int(body.get("top_k", 5))
                cost_bps = float(body.get("cost_bps", 30.0))
                include_holdout = bool(body.get("include_holdout", False))
                min_esg_cov = float(body.get("min_esg_cov", 0.0))
                save_name = str(body.get("save_name", "")).strip()

                res = _simulate_strategy(
                    conn,
                    model_name=model_name,
                    top_k=top_k,
                    cost_bps=cost_bps,
                    include_holdout=include_holdout,
                    min_esg_cov=min_esg_cov,
                )
                if "error" in res:
                    self._send_json(res, status=400)
                    return

                if save_name:
                    m = res["metrics"]
                    with conn:
                        cur = conn.execute(
                            """INSERT INTO saved_portfolios(
                                   name, model_name, top_k, cost_bps, min_esg_cov,
                                   cagr_net, cagr_tri, sharpe_net, sortino_net, max_drawdown,
                                   mean_63d_spread, n_quarters, curve_json, created_at
                               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                save_name[:80], model_name, top_k, cost_bps, min_esg_cov,
                                m["cagr_net"], m["cagr_tri"], m["sharpe_net"], m["sortino_net"],
                                m["max_drawdown"], m["mean_63d_spread"], m["n_quarters"],
                                json.dumps(res["curve"]), now_str,
                            ),
                        )
                        res["saved_id"] = cur.lastrowid
                self._send_json(res)
                return

            self._send_json({"error": "Unknown POST endpoint"}, status=404)
        finally:
            conn.close()

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        conn = get_connection(self.db_path)
        try:
            if path.startswith("/api/watchlist/"):
                key = path.split("/api/watchlist/", 1)[1].strip("/")
                with conn:
                    if key.isdigit():
                        conn.execute("DELETE FROM watchlist_items WHERE id = ?", (int(key),))
                    else:
                        conn.execute("DELETE FROM watchlist_items WHERE company_id = ?", (key.upper(),))
                self._send_json({"status": "deleted"})
                return

            if path.startswith("/api/portfolios/"):
                key = path.split("/api/portfolios/", 1)[1].strip("/")
                if not key.isdigit():
                    self._send_json({"error": "Invalid portfolio id"}, status=400)
                    return
                with conn:
                    conn.execute("DELETE FROM saved_portfolios WHERE id = ?", (int(key),))
                self._send_json({"status": "deleted"})
                return

            self._send_json({"error": "Unknown DELETE endpoint"}, status=404)
        finally:
            conn.close()


def run_server(host: str = "127.0.0.1", port: int = 8000, db_path: Path = DB_PATH) -> None:
    build_database(db_path=db_path)
    SIRPSHandler.db_path = db_path
    srv = ThreadingHTTPServer((host, port), SIRPSHandler)
    print(f"SIRPS Full-Stack Web App running at http://{host}:{port} (DB: {db_path})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SIRPS web server...")
    finally:
        srv.server_close()
