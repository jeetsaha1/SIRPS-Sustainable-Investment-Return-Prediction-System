/* SIRPS Full-Stack Dynamic Web Client (Webflow Showcase + Light/Dark Theme + Compare + Live Simulator) */

const state = {
  route: "overview",
  theme: localStorage.getItem("sirps_theme") || "light",
  companySym: "TATAPOWER",
  searchQuery: "",
  chip: "all",
  sortBy: "market_cap_cr",
  compareList: [], // up to 3 stocks for side-by-side comparison
  overview: null,
  research: null,
  companiesCache: [],
  watchlist: [],
  portfolios: [],
  lastSim: null,
  regimeDays: 750,
  companyDays: 750,
  companyPredModel: "",
  researchTab: "expAB",
};

const api = {
  async get(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    return r.json();
  },
  async post(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    return r.json();
  },
  async del(url) {
    const r = await fetch(url, { method: "DELETE" });
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    return r.json();
  },
};

function applyTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("sirps_theme", state.theme);
  const icon = document.getElementById("themeIcon");
  const lbl = document.getElementById("themeLabel");
  if (icon && lbl) {
    if (state.theme === "dark") {
      icon.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>`;
      lbl.textContent = "Light";
    } else {
      icon.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;
      lbl.textContent = "Dark";
    }
  }
}

function toast(msg) {
  const box = document.getElementById("toastBox");
  box.textContent = msg;
  box.style.display = "block";
  clearTimeout(window.__toastT);
  window.__toastT = setTimeout(() => { box.style.display = "none"; }, 2600);
}

const pct = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : (v * 100).toFixed(d) + "%";
const num = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d });
const signedPct = (v, d = 1) => {
  if (v === null || v === undefined || Number.isNaN(v)) return '<span style="color:var(--muted)">—</span>';
  const cls = v >= 0 ? "pos" : "neg";
  return `<span class="${cls}">${v >= 0 ? "+" : ""}${(v * 100).toFixed(d)}%</span>`;
};
const regimeBadge = (reg) => {
  const r = reg || "Neutral";
  const cls = r === "Bull" ? "badge-bull" : r === "Bear" ? "badge-bear" : "badge-neutral";
  return `<span class="badge ${cls}">${r}</span>`;
};

const ESG_LABELS = {
  esg_renewable_share: ["Renewable Energy Share", "% of Total GJ"],
  esg_energy_intensity: ["Energy Intensity", "GJ / INR Cr"],
  esg_emissions_intensity: ["Scope 1+2 Carbon Intensity", "tCO2e / INR Cr"],
  esg_water_intensity: ["Water Intensity", "kL / INR Cr"],
  esg_waste_recovery_rate: ["Waste Recovery / Recycling Rate", "Ratio (0-1)"],
  esg_ltifr: ["Worker Safety (LTIFR)", "per 1M hrs"],
  esg_women_workforce_pct: ["Women in Workforce", "%"],
  esg_independent_directors_pct: ["Independent Directors", "% Board"],
};

function buildSparkSvg(pts, isUp) {
  if (!pts || pts.length < 2) {
    return `<svg class="spark-svg" viewBox="0 0 260 76"><line x1="8" y1="38" x2="252" y2="38" stroke="rgba(255,255,255,0.22)" stroke-dasharray="4 4"/></svg>`;
  }
  const min = Math.min(...pts);
  const max = Math.max(...pts);
  const span = Math.max(1e-6, max - min);
  const w = 260, h = 76, px = 4, py = 8;
  const coords = pts.map((v, i) => {
    const x = px + (i / (pts.length - 1)) * (w - 2 * px);
    const y = h - py - ((v - min) / span) * (h - 2 * py);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const stroke = isUp ? "#34d399" : "#fb7185";
  const fill = isUp ? "rgba(52,211,153,0.16)" : "rgba(251,113,133,0.16)";
  const area = `M ${px},${h - 2} L ${coords.join(" L ")} L ${(w - px).toFixed(1)},${h - 2} Z`;
  return `
    <svg class="spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <path d="${area}" fill="${fill}"/>
      <polyline points="${coords.join(" ")}" fill="none" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  `;
}

function setHash(h) { window.location.hash = h; }

function renderCompareBar() {
  const bar = document.getElementById("compareBar");
  if (!state.compareList.length) { bar.style.display = "none"; return; }
  bar.style.display = "block";
  bar.innerHTML = `
    <div class="compare-inner">
      <div class="compare-chips">
        <strong style="font-size:13px;">Comparing (${state.compareList.length}/3):</strong>
        ${state.compareList.map((s) => `<span class="badge badge-esg">${s} <button type="button" onclick="window.__removeCompare('${s}')" style="border:none;background:transparent;color:inherit;cursor:pointer;font-weight:800;margin-left:4px;">&times;</button></span>`).join("")}
      </div>
      <div style="display:flex; gap:8px;">
        <button class="btn btn-primary btn-sm" id="goCompareBtn" ${state.compareList.length < 2 ? "disabled" : ""}>Compare Side-by-Side</button>
        <button class="btn btn-outline btn-sm" id="clearCompareBtn">Clear</button>
      </div>
    </div>
  `;
  document.getElementById("goCompareBtn").onclick = () => setHash("#compare");
  document.getElementById("clearCompareBtn").onclick = () => { state.compareList = []; renderCompareBar(); if (state.route === "overview") renderDiscover(); };
}

window.__removeCompare = (sym) => {
  state.compareList = state.compareList.filter((s) => s !== sym);
  renderCompareBar();
  if (state.route === "overview") renderDiscover();
  else if (state.route === "compare") renderCompare();
};

async function bootstrapHeader() {
  try {
    const ov = await api.get("/api/overview");
    state.overview = ov;
    const lm = ov.latest_market || {};
    document.getElementById("footerCutoff").textContent = lm.date || "2026-12-11";
    document.getElementById("navWatchCnt").textContent = ov.counts.watchlist;
    const pill = document.getElementById("topRegimePill");
    const reg = lm.confirmed_regime || "Neutral";
    pill.textContent = `Market Weather: ${reg}`;
    pill.className = `nav-status ${reg === "Bull" ? "badge-bull" : reg === "Bear" ? "badge-bear" : "badge-neutral"}`;
  } catch (e) { console.error("Bootstrap error:", e); }
}

/* ==================== VIEW 1: DISCOVER SHOWCASE ==================== */
async function renderDiscover() {
  const ov = state.overview || await api.get("/api/overview");
  state.overview = ov;
  const lm = ov.latest_market || {};
  const root = document.getElementById("appRoot");

  root.innerHTML = `
    <section class="hero">
      <div class="hero-pill">
        <span class="hero-pill-dot">S</span>
        <span>Built on ${ov.counts.companies} Real NSE Clean-Energy Filings</span>
      </div>
      <h1>Discover <span class="accent-blue">Sustainable</span> alpha<br/>signals across clean energy</h1>
      <p class="hero-sub">
        Explore point-in-time financials, SEBI BRSR sustainability disclosures, causal Bull/Bear weather, and 63-day return forecasts. Compare firms side-by-side or run custom simulations saved to SQLite.
      </p>

      <div class="hero-search-wrap">
        <div class="search-shell">
          <span class="search-shell-icon" aria-hidden="true">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
              <circle cx="11" cy="11" r="8"></circle><path d="m21 21-4.35-4.35"></path>
            </svg>
          </span>
          <input id="heroSearchInput" class="hero-search" type="text" value="${state.searchQuery}" placeholder="Search ticker, solar, wind, hydro, waste (e.g. TATAPOWER)..." />
          <button id="heroSearchClear" type="button" class="search-clear-btn ${state.searchQuery ? "visible" : ""}" title="Clear search">&times;</button>
        </div>
      </div>

      <div class="filter-chips" id="heroChips">
        <button class="chip ${state.chip === "all" ? "active" : ""}" data-chip="all">All (${ov.counts.companies})</button>
        <button class="chip ${state.chip === "multi" ? "active" : ""}" data-chip="multi">Multi-Year History</button>
        <button class="chip ${state.chip === "ipo" ? "active" : ""}" data-chip="ipo">2024 Pure-Play IPOs</button>
        <button class="chip ${state.chip === "high_esg" ? "active" : ""}" data-chip="high_esg">High BRSR ESG (75%+)</button>
        <button class="chip ${state.chip === "momentum" ? "active" : ""}" data-chip="momentum">Top 3M Momentum</button>
        <button class="chip ${state.chip === "watchlist" ? "active" : ""}" data-chip="watchlist">My Watchlist (${ov.counts.watchlist})</button>
      </div>
    </section>

    <section class="container showcase-section">
      <div class="pulse-strip">
        <div class="pulse-item"><span>Market Weather</span><strong>${lm.confirmed_regime || "Neutral"} (${num(lm.nifty_close, 0)})</strong></div>
        <div class="pulse-item"><span>India VIX &amp; T-Bill</span><strong>${num(lm.india_vix, 2)} VIX &middot; ${num(lm.rbi_91d_tbill_pct, 2)}%</strong></div>
        <div class="pulse-item"><span>Exp A Best Staggered Sharpe</span><strong style="color:var(--blue)">1.688 (A_RandomForest @ 30bps)</strong></div>
        <div class="pulse-item"><span>2026 Holdout ESG Lift</span><strong style="color:var(--green)">+0.0676 IC (B_RandomForest)</strong></div>
      </div>

      <div class="section-bar">
        <div>
          <h2 id="gridHeading">Showing verified clean-energy companies</h2>
          <p id="gridSub">Click any card to open its full dossier, save to Watchlist, or tick <strong>Compare</strong> on up to 3 companies.</p>
        </div>
        <select id="gridSortSelect" class="sort-select">
          <option value="market_cap_cr" ${state.sortBy === "market_cap_cr" ? "selected" : ""}>Largest Market Cap</option>
          <option value="ret_63d" ${state.sortBy === "ret_63d" ? "selected" : ""}>Top 3M Momentum</option>
          <option value="esg_coverage_ratio" ${state.sortBy === "esg_coverage_ratio" ? "selected" : ""}>Highest BRSR ESG</option>
          <option value="roe" ${state.sortBy === "roe" ? "selected" : ""}>Highest ROE</option>
          <option value="book_to_price" ${state.sortBy === "book_to_price" ? "selected" : ""}>Deepest Value (B/P)</option>
          <option value="company_id" ${state.sortBy === "company_id" ? "selected" : ""}>Symbol A–Z</option>
        </select>
      </div>

      <div class="showcase-grid" id="showcaseGrid">
        <div class="card">Loading company showcase...</div>
      </div>
    </section>
  `;

  async function refreshGrid() {
    const q = encodeURIComponent(state.searchQuery);
    let grp = "ALL", cov = 0, watchOnly = 0, sort = state.sortBy, dir = sort === "company_id" ? "asc" : "desc";
    if (state.chip === "multi") grp = "Core_MultiYear";
    else if (state.chip === "ipo") grp = "Core_IPO_2024";
    else if (state.chip === "high_esg") cov = 0.75;
    else if (state.chip === "momentum") { sort = "ret_63d"; dir = "desc"; }
    else if (state.chip === "watchlist") watchOnly = 1;

    const data = await api.get(`/api/screener?q=${q}&group=${grp}&min_esg_cov=${cov}&watch_only=${watchOnly}&sort=${sort}&dir=${dir}`);
    const list = data.companies || [];
    state.companiesCache = list;

    const grid = document.getElementById("showcaseGrid");
    document.getElementById("gridHeading").textContent = `Showing ${list.length} verified clean-energy ${list.length === 1 ? "company" : "companies"}`;

    if (!list.length) {
      grid.innerHTML = `<div class="card" style="grid-column: 1 / -1; text-align:center; padding:40px;">No companies match "${state.searchQuery}". <button class="btn btn-outline btn-sm" id="resetFiltersBtn">Reset Filters</button></div>`;
      document.getElementById("resetFiltersBtn")?.addEventListener("click", () => { state.searchQuery = ""; state.chip = "all"; renderDiscover(); });
      return;
    }

    const themes = ["theme-blue", "theme-green", "theme-slate"];
    grid.innerHTML = list.map((c, idx) => {
      const r63 = c.ret_63d;
      const isUp = (r63 ?? 0) >= 0;
      const esgTxt = c.has_esg ? `BRSR ${pct(c.esg_coverage_ratio, 0)}` : (c.universe_group === "Core_IPO_2024" ? "2024 IPO" : "NR");
      const initials = c.company_id.slice(0, 2);
      const inCmp = state.compareList.includes(c.company_id);
      return `
        <article class="show-card" style="animation-delay:${Math.min(idx * 22, 260)}ms">
          <div class="card-preview ${themes[idx % themes.length]}" data-open="${c.company_id}">
            <div class="preview-top">
              <span class="preview-tag">${esgTxt}</span>
              <span class="preview-ret ${isUp ? "up" : "down"}">${r63 !== null ? (isUp ? "+" : "") + (r63 * 100).toFixed(1) + "% (3M)" : "—"}</span>
            </div>
            ${buildSparkSvg(c.spark, isUp)}
            <div class="preview-bottom">
              <span>INR ${num(c.latest_adj_close, 2)}</span>
              <span>MCap: ${num(c.market_cap_cr, 0)} Cr</span>
            </div>
          </div>
          <div class="card-meta">
            <div class="card-meta-top">
              <div class="co-ident" data-open="${c.company_id}">
                <div class="co-avatar">${initials}</div>
                <div style="min-width:0;">
                  <div class="co-title">${c.company_id} &middot; ${c.name}</div>
                  <div class="co-sub">${c.sub_sector || c.sector} &middot; ROE ${pct(c.roe, 1)}</div>
                </div>
              </div>
              <button class="btn btn-sm ${c.in_watchlist ? "btn-primary" : "btn-outline"} watch-btn" data-sym="${c.company_id}" data-in="${c.in_watchlist ? 1 : 0}">
                ${c.in_watchlist ? "Saved" : "+ Watch"}
              </button>
            </div>
            <div class="card-actions">
              <span style="color:var(--muted)">Beta ${num(c.beta_126d, 2)} &middot; B/P ${num(c.book_to_price, 2)}</span>
              <button class="btn btn-sm ${inCmp ? "btn-primary" : "btn-outline"} cmp-btn" data-sym="${c.company_id}">${inCmp ? "Comparing ✓" : "+ Compare"}</button>
            </div>
          </div>
        </article>
      `;
    }).join("");

    grid.querySelectorAll("[data-open]").forEach((el) => { el.onclick = () => setHash(`#company/${el.dataset.open}`); });
    grid.querySelectorAll(".watch-btn").forEach((btn) => {
      btn.onclick = async (e) => {
        e.stopPropagation();
        const sym = btn.dataset.sym;
        if (btn.dataset.in === "1") { await api.del(`/api/watchlist/${sym}`); toast(`Removed ${sym} from watchlist`); }
        else { await api.post("/api/watchlist", { company_id: sym, conviction: "Medium", target_weight: 15, notes: "Saved from Discover showcase" }); toast(`Saved ${sym} to SQLite watchlist`); }
        await bootstrapHeader();
        refreshGrid();
      };
    });
    grid.querySelectorAll(".cmp-btn").forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const sym = btn.dataset.sym;
        if (state.compareList.includes(sym)) state.compareList = state.compareList.filter((x) => x !== sym);
        else if (state.compareList.length >= 3) { toast("Select up to 3 companies to compare"); return; }
        else state.compareList.push(sym);
        renderCompareBar();
        refreshGrid();
      };
    });
  }

  const inp = document.getElementById("heroSearchInput");
  const clr = document.getElementById("heroSearchClear");
  let deb;
  inp.addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    clr.classList.toggle("visible", !!state.searchQuery);
    clearTimeout(deb);
    deb = setTimeout(refreshGrid, 120);
  });
  clr.onclick = () => { state.searchQuery = ""; inp.value = ""; clr.classList.remove("visible"); inp.focus(); refreshGrid(); };
  document.querySelectorAll("#heroChips .chip").forEach((c) => {
    c.onclick = () => {
      state.chip = c.dataset.chip;
      document.querySelectorAll("#heroChips .chip").forEach((x) => x.classList.toggle("active", x === c));
      refreshGrid();
    };
  });
  document.getElementById("gridSortSelect").onchange = (e) => { state.sortBy = e.target.value; refreshGrid(); };
  await refreshGrid();
}

/* ==================== VIEW 1B: DYNAMIC MULTI-STOCK COMPARE ==================== */
async function renderCompare() {
  const syms = state.compareList.length >= 2 ? state.compareList : ["TATAPOWER", "BORORENEW", "WAAREEENER"];
  const root = document.getElementById("appRoot");
  const payloads = await Promise.all(syms.map((s) => api.get(`/api/company/${s}?days=504`)));
  const colors = ["#146ef5", "#0f9d58", "#d97706"];

  // Align on intersection/union of latest dates
  const dateSet = new Set();
  payloads.forEach((p) => (p.prices || []).forEach((x) => dateSet.add(x.date)));
  const dates = Array.from(dateSet).sort().slice(-360);

  const series = payloads.map((p, idx) => {
    const map = {};
    (p.prices || []).forEach((x) => { map[x.date] = x.adj_close; });
    let base = null;
    for (const d of dates) { if (map[d] > 0) { base = map[d]; break; } }
    return {
      name: `${p.company.company_id} (Base 100)`,
      color: colors[idx % colors.length],
      width: 2.3,
      values: dates.map((d) => (map[d] && base ? (map[d] / base) * 100 : null)),
    };
  });

  root.innerHTML = `
    <div class="subpage">
      <div class="page-header">
        <div>
          <h1>Side-by-Side Comparison: ${syms.join(" vs ")}</h1>
          <p>Normalized price trajectory, profitability ratios, valuation, and verified BRSR sustainability metrics.</p>
        </div>
        <button class="btn btn-outline" onclick="window.location.hash='#overview'">Back to Discover</button>
      </div>
      <div class="card" style="margin-bottom:20px;">
        <div class="card-title">Relative Performance Overlay (Normalized Base = 100)</div>
        <div class="chart-box tall" id="cmpChart"></div>
      </div>
      <div class="card">
        <div class="card-title">Fundamental &amp; BRSR ESG Matrix</div>
        <div class="table-wrap">
          <table>
            <thead><tr><th class="left">Metric</th>${payloads.map((p) => `<th><a href="#company/${p.company.company_id}">${p.company.company_id}</a></th>`).join("")}</tr></thead>
            <tbody>
              <tr><td class="left">Sub-Sector</td>${payloads.map((p) => `<td>${p.company.sub_sector || "—"}</td>`).join("")}</tr>
              <tr><td class="left">Latest Adj. Price (INR)</td>${payloads.map((p) => `<td>${num(p.company.latest_adj_close, 2)}</td>`).join("")}</tr>
              <tr><td class="left">Market Cap (INR Cr)</td>${payloads.map((p) => `<td>${num(p.company.market_cap_cr, 0)}</td>`).join("")}</tr>
              <tr><td class="left">3M Return (63d)</td>${payloads.map((p) => `<td>${signedPct(p.company.ret_63d, 1)}</td>`).join("")}</tr>
              <tr><td class="left">ROE</td>${payloads.map((p) => `<td>${pct(p.company.roe, 1)}</td>`).join("")}</tr>
              <tr><td class="left">Net Profit Margin</td>${payloads.map((p) => `<td>${pct(p.company.net_margin, 1)}</td>`).join("")}</tr>
              <tr><td class="left">Book / Price (Value)</td>${payloads.map((p) => `<td>${num(p.company.book_to_price, 2)}</td>`).join("")}</tr>
              <tr><td class="left">BRSR ESG Coverage</td>${payloads.map((p) => `<td><span class="badge badge-esg">${pct(p.company.esg_coverage_ratio, 0)}</span></td>`).join("")}</tr>
              <tr><td class="left">Renewable Energy Share</td>${payloads.map((p) => `<td>${pct(p.company.esg_renewable_share, 1)}</td>`).join("")}</tr>
              <tr><td class="left">Waste Recovery Rate</td>${payloads.map((p) => `<td>${pct(p.company.esg_waste_recovery_rate, 1)}</td>`).join("")}</tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
  SIRPSCharts.drawLineChart(document.getElementById("cmpChart"), { xLabels: dates, yFormat: (v) => Number(v).toFixed(0), series });
}

/* ==================== VIEW 2: MARKET WEATHER & SIGNALS ==================== */
async function renderWeather() {
  const root = document.getElementById("appRoot");
  const ov = await api.get("/api/overview");
  const lm = ov.latest_market || {};
  root.innerHTML = `
    <div class="subpage">
      <div class="page-header">
        <div><h1>Market Weather &amp; Causal Regimes</h1><p>NIFTY 50 regime detection (MA50 vs MA200 + 252d Drawdown + 3-day Causal Confirmation) &amp; latest ${ov.lead_model || "A_RandomForest"} picks.</p></div>
        <div class="pill-group" id="ovDaySwitch">
          ${[252, 750, 1500, 3204].map((d) => `<button class="pill-btn ${state.regimeDays === d ? "active" : ""}" data-days="${d}">${d === 3204 ? "MAX" : Math.round(d / 252) + "Y"}</button>`).join("")}
        </div>
      </div>
      <div class="grid-4">
        <div class="card"><div class="kpi-lbl">Market Weather</div><div class="kpi-val">${regimeBadge(lm.confirmed_regime)}</div><div class="kpi-note">NIFTY ${num(lm.nifty_close, 0)} &middot; DD ${pct(lm.drawdown_252, 1)}</div></div>
        <div class="card"><div class="kpi-lbl">India VIX &amp; RBI Rate</div><div class="kpi-val">${num(lm.india_vix, 2)} VIX</div><div class="kpi-note">91d T-Bill Yield: ${num(lm.rbi_91d_tbill_pct, 2)}%</div></div>
        <div class="card"><div class="kpi-lbl">Best Staggered Top-5 Sharpe</div><div class="kpi-val" style="color:var(--blue)">1.688</div><div class="kpi-note">A_RandomForest @ 30 bps (p=0.042 vs random)</div></div>
        <div class="card"><div class="kpi-lbl">2026 Holdout Clark-West H1</div><div class="kpi-val" style="color:var(--green)">p &lt; 0.032</div><div class="kpi-note">B_RandomForest Rank-IC +0.0676</div></div>
      </div>
      <div class="card" style="margin-bottom:20px;">
        <div class="card-title"><span>NIFTY 50 Index vs MA50 / MA200 (Shaded by Causal Regime)</span><span class="badge badge-muted">Green = Bull &middot; Amber = Neutral &middot; Red = Bear</span></div>
        <div class="chart-box tall" id="ovRegimeChart"></div>
      </div>
      <div class="grid-2">
        <div class="card"><div class="card-title">Top Ranked Cohort (<code>${ov.lead_model || "A_RandomForest"}</code>, ${ov.latest_xgb_cohort_date || ""})</div>
          <div class="table-wrap"><table><thead><tr><th class="left">Stock</th><th>Predicted</th><th>Actual</th><th>Error</th><th>80% Interval</th><th>In CI?</th></tr></thead><tbody>
            ${(ov.top_xgb_cohort || []).map((r) => {
              const err = (r.pred_error !== undefined && r.pred_error !== null) ? r.pred_error : ((r.y_excess !== null && r.yhat !== null) ? (r.y_excess - r.yhat) : null);
              const inCi = (r.y_excess !== null && r.pred_p10 !== null && r.pred_p90 !== null) ? (r.y_excess >= r.pred_p10 && r.y_excess <= r.pred_p90) : null;
              const ciBadge = inCi === null ? "—" : (inCi ? '<span class="badge badge-bull">Yes</span>' : '<span class="badge badge-bear">No</span>');
              return `<tr><td class="left"><a href="#company/${r.company_id}"><strong>${r.company_id}</strong></a></td><td>${signedPct(r.yhat, 1)}</td><td>${signedPct(r.y_excess, 1)}</td><td>${signedPct(err, 1)}</td><td>${pct(r.pred_p10, 0)} .. ${pct(r.pred_p90, 0)}</td><td>${ciBadge}</td></tr>`;
            }).join("")}
          </tbody></table></div>
        </div>
        <div class="card"><div class="card-title">BRSR Sustainability Leaders</div>
          <div class="table-wrap"><table><thead><tr><th class="left">Stock</th><th>FY</th><th>Coverage</th><th>Waste Rec.</th><th>ROE</th></tr></thead><tbody>
            ${(ov.esg_leaders || []).map((r) => `<tr><td class="left"><a href="#company/${r.company_id}"><strong>${r.company_id}</strong></a></td><td>${r.esg_fiscal_year || "—"}</td><td><span class="badge badge-esg">${pct(r.esg_coverage_ratio, 0)}</span></td><td>${r.esg_waste_recovery_rate !== null ? pct(r.esg_waste_recovery_rate, 0) : "—"}</td><td>${pct(r.roe, 1)}</td></tr>`).join("")}
          </tbody></table></div>
        </div>
      </div>
    </div>`;
  document.querySelectorAll("#ovDaySwitch .pill-btn").forEach((b) => { b.onclick = () => { state.regimeDays = Number(b.dataset.days); renderWeather(); }; });
  const regData = await api.get(`/api/regimes?days=${state.regimeDays}`);
  const ser = regData.series || [];
  SIRPSCharts.drawLineChart(document.getElementById("ovRegimeChart"), {
    xLabels: ser.map((x) => x.date), regimes: ser.map((x) => x.confirmed_regime),
    yFormat: (v) => Number(v).toLocaleString("en-IN", { maximumFractionDigits: 0 }),
    series: [
      { name: "NIFTY 50", values: ser.map((x) => x.nifty_close), color: state.theme === "dark" ? "#f3f6fb" : "#08080a", width: 2 },
      { name: "50-Day MA", values: ser.map((x) => x.ma50), color: "#146ef5", width: 1.5, dash: [4, 3] },
      { name: "200-Day MA", values: ser.map((x) => x.ma200), color: "#d97706", width: 1.5, dash: [6, 4] },
    ],
  });
}

/* ==================== VIEW 3: COMPANY DEEP-DIVE ==================== */
async function renderCompany(symArg) {
  const sym = (symArg || state.companySym || "TATAPOWER").toUpperCase();
  state.companySym = sym;
  const root = document.getElementById("appRoot");
  const data = await api.get(`/api/company/${sym}?days=${state.companyDays}`);
  const c = data.company;
  const wi = data.watchlist_item;
  const relList = data.reliability_by_model || [];
  const availMods = Array.from(new Set((data.predictions || []).map((r) => r.model)));
  const defaultMod = availMods.includes("A_XGBoost") ? "A_XGBoost" : (availMods.includes("A_RandomForest") ? "A_RandomForest" : (availMods[0] || "A_RandomForest"));
  const activePredMod = availMods.includes(state.companyPredModel) ? state.companyPredModel : defaultMod;
  state.companyPredModel = activePredMod;
  const activePreds = (data.predictions || []).filter((r) => r.model === activePredMod);
  const activeRel = relList.find((r) => r.model === activePredMod) || {};
  const recentPredRows = [...activePreds].reverse();

  root.innerHTML = `
    <div class="subpage">
      <div class="page-header">
        <div><h1>${c.company_id} — ${c.name}</h1><p>${c.sub_sector || c.sector} &middot; ISIN: <code>${c.isin || "—"}</code> &middot; First PIT Date: ${c.entry_date}</p></div>
        <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
          <select id="coSelector">${data.universe_symbols.map((s) => `<option value="${s}" ${s === sym ? "selected" : ""}>${s}</option>`).join("")}</select>
          <div class="pill-group" id="coDaysSwitch">
            ${[252, 750, 1260, 3204].map((d) => `<button class="pill-btn ${state.companyDays === d ? "active" : ""}" data-days="${d}">${d === 3204 ? "MAX" : Math.round(d / 252) + "Y"}</button>`).join("")}
          </div>
        </div>
      </div>

      <div class="grid-4">
        <div class="card"><div class="kpi-lbl">Latest Adj. Price</div><div class="kpi-val">INR ${num(c.latest_adj_close, 2)}</div><div class="kpi-note">63d: ${signedPct(c.ret_63d, 1)} &middot; RSI: ${num(c.rsi_14, 1)}</div></div>
        <div class="card"><div class="kpi-lbl">Market Cap &amp; Beta</div><div class="kpi-val">INR ${num(c.market_cap_cr, 0)} Cr</div><div class="kpi-note">ADTV: INR ${num(c.adtv_252d_median_cr, 2)} Cr &middot; Beta: ${num(c.beta_126d, 2)}</div></div>
        <div class="card"><div class="kpi-lbl">Profitability (PIT)</div><div class="kpi-val">${pct(c.roe, 1)} ROE</div><div class="kpi-note">Margin ${pct(c.net_margin, 1)} &middot; Rev YoY ${signedPct(c.rev_growth_yoy, 1)}</div></div>
        <div class="card"><div class="kpi-lbl">BRSR ESG Disclosure</div><div class="kpi-val">${c.has_esg ? pct(c.esg_coverage_ratio, 0) : "NR"}</div><div class="kpi-note">Latest FY: ${c.esg_fiscal_year || "Pending / Not Filed"}</div></div>
      </div>

      <div class="grid-asymm">
        <div class="card"><div class="card-title">Stock Growth vs NIFTY 50 TRI (Base = 100)</div><div class="chart-box" id="coPriceChart"></div></div>
        <div class="card">
          <div class="card-title">Save to Personal Watchlist (SQLite)</div>
          <div class="field" style="margin-bottom:10px;"><label>Conviction Tier</label><select id="wConviction">${["High", "Medium", "Watch"].map((x) => `<option value="${x}" ${wi && wi.conviction === x ? "selected" : ""}>${x}</option>`).join("")}</select></div>
          <div class="field" style="margin-bottom:10px;"><label>Target Weight (%)</label><input type="number" id="wWeight" min="0" max="100" step="5" value="${wi ? wi.target_weight : 15}" /></div>
          <div class="field" style="margin-bottom:12px;"><label>Thesis Notes</label><textarea id="wNotes" rows="3" placeholder="Research thesis...">${wi ? wi.notes : ""}</textarea></div>
          <div style="display:flex; gap:8px;">
            <button class="btn btn-primary" id="wSaveBtn">${wi ? "Update Watchlist" : "Add to Watchlist"}</button>
            ${wi ? `<button class="btn btn-danger" id="wDelBtn">Remove</button>` : ""}
          </div>
        </div>
      </div>

      <div class="card" style="margin-bottom:20px;">
        <div class="card-title" style="flex-wrap:wrap;">
          <span>63d Forecast vs Actual Return, Prediction Error &amp; Causal 80% Confidence Interval</span>
          <div style="display:flex; gap:8px; align-items:center;">
            <label for="coPredModSel" style="font-size:12px; color:var(--muted);">Model:</label>
            <select id="coPredModSel" style="padding:4px 8px; border-radius:6px; border:1px solid var(--border-strong); background:var(--surface-elevated); color:var(--text); font-size:12.5px;">
              ${availMods.map((m) => `<option value="${m}" ${m === activePredMod ? "selected" : ""}>${m}</option>`).join("") || `<option value="A_RandomForest">A_RandomForest</option>`}
            </select>
            <span class="badge badge-esg">Target: target_end_date &lt; t</span>
          </div>
        </div>

        <div class="grid-4" style="margin:12px 0 14px;">
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">Direction Hit Rate</div><div class="kpi-val" style="font-size:20px;">${activeRel.dir_acc !== undefined && activeRel.dir_acc !== null ? pct(activeRel.dir_acc, 1) : "—"}</div><div class="kpi-note">${activeRel.n_matured || 0} matured cohorts</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">Prediction Error (RMSE / MAE)</div><div class="kpi-val" style="font-size:20px;">${activeRel.rmse !== undefined && activeRel.rmse !== null ? pct(activeRel.rmse, 1) : "—"} / ${activeRel.mae !== undefined && activeRel.mae !== null ? pct(activeRel.mae, 1) : "—"}</div><div class="kpi-note">Mean Bias: ${signedPct(activeRel.mean_bias, 2)}</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">80% Interval Capture</div><div class="kpi-val ${(activeRel.conformal_80_capture ?? 0) >= 0.78 ? "pos" : "neg"}" style="font-size:20px;">${activeRel.conformal_80_capture !== undefined && activeRel.conformal_80_capture !== null ? pct(activeRel.conformal_80_capture, 1) : "—"}</div><div class="kpi-note">${activeRel.n_calibrated || 0} calibrated rows</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">Avg 80% Half-Width</div><div class="kpi-val" style="font-size:20px;">${activeRel.avg_halfwidth !== undefined && activeRel.avg_halfwidth !== null ? "&plusmn;" + pct(activeRel.avg_halfwidth, 1) : "—"}</div><div class="kpi-note">Causal split-conformal margin</div></div>
        </div>

        <div class="chart-box" id="coPredChart"></div>

        <div class="grid-2" style="margin-top:16px; margin-bottom:0;">
          <div>
            <div style="font-size:13px; font-weight:700; margin-bottom:8px;">Cohort Log: Predicted vs Actual vs Error vs 80% CI (${recentPredRows.length} rows)</div>
            <div class="table-wrap" style="max-height:280px; overflow-y:auto;">
              <table>
                <thead><tr><th class="left">Date</th><th class="left">Regime</th><th>Predicted</th><th>Actual</th><th>Error</th><th>80% Interval</th><th>In CI?</th></tr></thead>
                <tbody>
                  ${recentPredRows.map((r) => {
                    const ciTxt = (r.pred_p10 !== null && r.pred_p90 !== null) ? `${pct(r.pred_p10, 1)} .. ${pct(r.pred_p90, 1)}` : '<span class="badge badge-muted">Warmup</span>';
                    const hitTxt = r.in_ci_80 === null ? "—" : (r.in_ci_80 ? '<span class="badge badge-bull">Yes</span>' : '<span class="badge badge-bear">No</span>');
                    return `<tr><td class="left">${r.date}</td><td class="left">${regimeBadge(r.regime)}</td><td>${signedPct(r.yhat, 1)}</td><td>${signedPct(r.y_excess, 1)}</td><td>${signedPct(r.pred_error, 1)}</td><td>${ciTxt}</td><td>${hitTxt}</td></tr>`;
                  }).join("") || `<tr><td colspan="7" class="left">No predictions yet for ${sym}.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>
          <div>
            <div style="font-size:13px; font-weight:700; margin-bottom:8px;">Model Comparison on ${sym} (Prediction Reliability)</div>
            <div class="table-wrap" style="max-height:280px; overflow-y:auto;">
              <table>
                <thead><tr><th class="left">Model</th><th>Obs</th><th>Hit Rate</th><th>RMSE</th><th>MAE</th><th>80% Capture</th><th>Half-Width</th></tr></thead>
                <tbody>
                  ${relList.map((r) => `<tr><td class="left"><strong>${r.model}</strong></td><td>${r.n_matured}</td><td>${r.dir_acc !== null ? pct(r.dir_acc, 1) : "—"}</td><td>${r.rmse !== null ? pct(r.rmse, 1) : "—"}</td><td>${r.mae !== null ? pct(r.mae, 1) : "—"}</td><td class="${(r.conformal_80_capture ?? 0) >= 0.78 ? "pos" : "neg"}">${r.conformal_80_capture !== null ? pct(r.conformal_80_capture, 1) : "—"}</td><td>${r.avg_halfwidth !== null ? "&plusmn;" + pct(r.avg_halfwidth, 1) : "—"}</td></tr>`).join("") || `<tr><td colspan="7" class="left">No model reliability summary available.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card"><div class="card-title">BRSR ESG Disclosures &amp; Data Sources (${data.esg_facts.length} Records)</div>
          <div class="table-wrap" style="max-height:380px; overflow-y:auto;"><table><thead><tr><th class="left">FY</th><th class="left">Indicator</th><th>Value</th><th class="left">Source Document &amp; Page</th><th class="left">QA Status</th><th class="left">Usable From</th></tr></thead><tbody>
            ${data.esg_facts.map((e) => {
              const lbl = (ESG_LABELS[e.indicator_id] || [e.indicator_id])[0];
              const isShare = e.indicator_id === "esg_renewable_share" || e.indicator_id === "esg_waste_recovery_rate";
              const vTxt = e.value === null ? '<span class="badge badge-muted">NR</span>' : (isShare ? pct(e.value, 1) : num(e.value, 2));
              const srcShort = (e.source_doc || "—").replace(/\s*\(comparative\).*/i, " (comp.)");
              const pgTxt = e.page ? `p.${e.page}` : "";
              const qa = e.verified_by || "PENDING_SECOND_REVIEWER";
              const qaBadge = qa === "PENDING_SECOND_REVIEWER" ? '<span class="badge badge-neutral">Pending 2nd QA</span>' : `<span class="badge badge-bull">${qa === "PILOT_PDF_AUDIT" ? "Pilot PDF Audit" : "PDF Scan QA"}</span>`;
              return `<tr><td class="left"><strong>${e.fiscal_year}</strong></td><td class="left">${lbl}</td><td>${vTxt} <span style="color:var(--muted);font-size:11px;">${e.unit_std || e.unit_raw || ""}</span></td><td class="left" style="max-width:220px;overflow:hidden;text-overflow:ellipsis;" title="${e.source_doc || ""} (${pgTxt})"><code>${srcShort}</code> ${pgTxt}</td><td class="left">${qaBadge}</td><td class="left">${e.available_date || "—"}</td></tr>`;
            }).join("") || `<tr><td colspan="6" class="left">No BRSR XML/PDF disclosures filed yet.</td></tr>`}
          </tbody></table></div>
        </div>
        <div class="card"><div class="card-title">Quarterly Financials PIT (${data.fundamentals.length} Quarters)</div>
          <div class="table-wrap" style="max-height:380px; overflow-y:auto;"><table><thead><tr><th class="left">Period End</th><th>Revenue (Cr)</th><th>Net Profit</th><th>EPS</th><th class="left">Source</th><th class="left">Available Date</th></tr></thead><tbody>
            ${[...data.fundamentals].reverse().map((q) => `<tr><td class="left"><strong>${q.period_end}</strong> (${q.basis})</td><td>${num(q.revenue_cr, 1)}</td><td class="${(q.net_profit_cr || 0) >= 0 ? "pos" : "neg"}">${num(q.net_profit_cr, 1)}</td><td>${num(q.eps_inr, 2)}</td><td class="left">${q.source || "—"}</td><td class="left">${q.available_date || "—"}</td></tr>`).join("")}
          </tbody></table></div>
        </div>
      </div>
    </div>`;

  document.getElementById("coSelector").onchange = (e) => setHash(`#company/${e.target.value}`);
  document.getElementById("coPredModSel")?.addEventListener("change", (e) => { state.companyPredModel = e.target.value; renderCompany(sym); });
  document.querySelectorAll("#coDaysSwitch .pill-btn").forEach((b) => { b.onclick = () => { state.companyDays = Number(b.dataset.days); renderCompany(sym); }; });
  document.getElementById("wSaveBtn").onclick = async () => {
    await api.post("/api/watchlist", { company_id: sym, conviction: document.getElementById("wConviction").value, target_weight: Number(document.getElementById("wWeight").value), notes: document.getElementById("wNotes").value });
    toast(`Saved ${sym} watchlist entry`); await bootstrapHeader(); renderCompany(sym);
  };
  document.getElementById("wDelBtn")?.addEventListener("click", async () => { await api.del(`/api/watchlist/${sym}`); toast(`Removed ${sym}`); await bootstrapHeader(); renderCompany(sym); });

  const p = data.prices || [];
  if (p.length >= 2) {
    const p0 = p.find((x) => x.adj_close > 0)?.adj_close || 1, t0 = p.find((x) => x.nifty_tri_close > 0)?.nifty_tri_close || 1;
    SIRPSCharts.drawLineChart(document.getElementById("coPriceChart"), {
      xLabels: p.map((x) => x.date), regimes: p.map((x) => x.confirmed_regime), yFormat: (v) => Number(v).toFixed(0),
      series: [{ name: `${sym} (Base 100)`, values: p.map((x) => x.adj_close ? (x.adj_close / p0) * 100 : null), color: "#3b82f6", width: 2.3 }, { name: "NIFTY 50 TRI (Base 100)", values: p.map((x) => x.nifty_tri_close ? (x.nifty_tri_close / t0) * 100 : null), color: "#d97706", width: 1.7, dash: [5, 3] }],
    });
  }
  if (activePreds.length >= 2) {
    SIRPSCharts.drawLineChart(document.getElementById("coPredChart"), {
      xLabels: activePreds.map((x) => x.date), regimes: activePreds.map((x) => x.regime), zeroLine: true, yFormat: (v) => (v * 100).toFixed(1) + "%",
      bands: [{ lower: activePreds.map((x) => x.pred_p10), upper: activePreds.map((x) => x.pred_p90), color: "rgba(59,130,246,0.16)" }],
      series: [{ name: `${activePredMod} Predicted 63d`, values: activePreds.map((x) => x.yhat), color: "#3b82f6", width: 2 }, { name: "Realized Excess Return", values: activePreds.map((x) => x.y_excess), color: "#10b981", width: 1.7, dash: [3, 2] }],
      tooltipExtra: (idx) => {
        const row = activePreds[idx];
        if (!row || row.pred_error === null || row.pred_error === undefined) return "";
        const ciTag = row.in_ci_80 === null ? "" : (row.in_ci_80 ? " (Inside 80% CI)" : " (Outside 80% CI)");
        return `<div style="color:#fbbf24">Prediction Error (Actual-Pred): <strong>${(row.pred_error >= 0 ? "+" : "") + (row.pred_error * 100).toFixed(1)}%</strong>${ciTag}</div>`;
      },
    });
  } else { document.getElementById("coPredChart").innerHTML = `<p style="padding:20px;color:var(--muted)">Not enough post-warmup out-of-sample predictions yet for ${sym}.</p>`; }
}

/* ==================== VIEW 4: INTERACTIVE PORTFOLIO LAB & WATCHLIST ==================== */
async function renderSimulator() {
  const root = document.getElementById("appRoot");
  const [watchRes, portRes] = await Promise.all([api.get("/api/watchlist"), api.get("/api/portfolios")]);
  state.watchlist = watchRes.items || [];
  state.portfolios = portRes.portfolios || [];

  root.innerHTML = `
    <div class="subpage">
      <div class="page-header">
        <div><h1>Interactive Portfolio Lab &amp; Watchlist</h1><p>Slide portfolio size or transaction friction to re-run backtests dynamically, and save strategies to SQLite.</p></div>
      </div>

      <div class="card" style="margin-bottom:20px;">
        <div class="card-title">Live Strategy Simulator (Auto-Updates on Change)</div>
        <div class="form-row">
          <div class="field"><label>Model</label>
            <select id="simModel">
              <option value="A_RandomForest" selected>A_RandomForest (2019–2025 Full)</option>
              <option value="A_Ridge">A_Ridge (2019–2025 Full)</option>
              <option value="B_RandomForest">B_RandomForest (+ESG Quarterly)</option>
              <option value="C_RandomForest">C_RandomForest (Identity Control)</option>
              <option value="A_prime_RandomForest">A'_RandomForest (Matched No-ESG)</option>
            </select>
          </div>
          <div class="field"><label>Top-K Stocks: <strong id="lblTopK">5</strong></label>
            <input type="range" id="simTopK" min="1" max="10" step="1" value="5" />
          </div>
          <div class="field"><label>Trading Cost: <strong id="lblCost">30 bps</strong></label>
            <input type="range" id="simCost" min="0" max="60" step="5" value="30" />
          </div>
          <div class="field"><label>ESG Filter</label>
            <select id="simEsg"><option value="0">All Available Firms</option><option value="0.6">BRSR >= 60% Coverage</option></select>
          </div>
          <div class="field"><label>2026 Holdout</label>
            <select id="simHoldout"><option value="0">2019–2025 OOS Only</option><option value="1">Include 2026 Holdout</option></select>
          </div>
        </div>
        <div class="form-row" style="margin-bottom:0;">
          <input type="text" id="simSaveName" placeholder="Scenario name (e.g. XGB Top-5 @ 30bps)..." style="min-width:260px;" />
          <button class="btn btn-primary" id="simSaveBtn">Save Scenario to DB</button>
        </div>
      </div>

      <div id="simResultArea" style="margin-bottom:20px;"></div>

      <div class="grid-2">
        <div class="card"><div class="card-title">Saved Strategy Scenarios (${state.portfolios.length})</div>
          <div class="table-wrap"><table><thead><tr><th class="left">Name</th><th>Model / K</th><th>Cost</th><th>Net CAGR</th><th>Sharpe</th><th>Action</th></tr></thead><tbody>
            ${state.portfolios.map((p) => `<tr><td class="left"><strong>${p.name}</strong></td><td>${p.model_name} (K=${p.top_k})</td><td>${p.cost_bps} bps</td><td class="${(p.cagr_net || 0) >= 0 ? "pos" : "neg"}">${pct(p.cagr_net, 1)}</td><td>${num(p.sharpe_net, 2)}</td><td><button class="btn btn-sm btn-danger del-port" data-id="${p.id}">Delete</button></td></tr>`).join("") || `<tr><td colspan="6" class="left">No saved strategies yet — slide parameters and save above!</td></tr>`}
          </tbody></table></div>
        </div>
        <div class="card"><div class="card-title">My Sustainable Watchlist (${state.watchlist.length})</div>
          <div class="table-wrap"><table><thead><tr><th class="left">Stock</th><th>Tier</th><th>Wt %</th><th class="left">Notes</th><th>Remove</th></tr></thead><tbody>
            ${state.watchlist.map((w) => `<tr><td class="left"><a href="#company/${w.company_id}"><strong>${w.company_id}</strong></a></td><td><span class="badge ${w.conviction === "High" ? "badge-bull" : "badge-neutral"}">${w.conviction}</span></td><td>${num(w.target_weight, 0)}%</td><td class="left" style="white-space:normal;">${w.notes || "—"}</td><td><button class="btn btn-sm btn-danger del-watch" data-id="${w.id}">&times;</button></td></tr>`).join("") || `<tr><td colspan="5" class="left">Watchlist is empty.</td></tr>`}
          </tbody></table></div>
        </div>
      </div>
    </div>`;

  async function executeSim(save) {
    const k = Number(document.getElementById("simTopK").value);
    const bps = Number(document.getElementById("simCost").value);
    document.getElementById("lblTopK").textContent = k;
    document.getElementById("lblCost").textContent = `${bps} bps`;
    const body = {
      model_name: document.getElementById("simModel").value,
      top_k: k, cost_bps: bps,
      min_esg_cov: Number(document.getElementById("simEsg").value),
      include_holdout: document.getElementById("simHoldout").value === "1",
      save_name: save ? (document.getElementById("simSaveName").value.trim() || `${document.getElementById("simModel").value} K=${k} @ ${bps}bps`) : "",
    };
    try {
      const res = await api.post("/api/simulate", body);
      state.lastSim = res;
      if (save) { toast(`Saved "${body.save_name}" to SQLite!`); renderSimulator(); return; }
      renderSimCard(res);
    } catch (e) { toast("Simulation note: " + e.message); }
  }

  function renderSimCard(res) {
    const m = res.metrics, lastCohort = res.curve[res.curve.length - 1] || {};
    document.getElementById("simResultArea").innerHTML = `
      <div class="card">
        <div class="card-title"><span>${res.params.model_name} (Top-${res.params.top_k}, ${res.params.cost_bps} bps/side, ${m.n_quarters} Qtrs)</span><span class="badge badge-esg">Latest Picks: ${(lastCohort.top_picks || []).join(", ")}</span></div>
        <div class="grid-4" style="margin-top:12px;">
          <div class="card" style="box-shadow:none;background:var(--surface-soft)"><div class="kpi-lbl">Net CAGR</div><div class="kpi-val ${m.cagr_net >= 0 ? "pos" : "neg"}">${pct(m.cagr_net, 2)}</div><div class="kpi-note">TRI: ${pct(m.cagr_tri, 2)} &middot; EW: ${pct(m.cagr_ew, 2)}</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft)"><div class="kpi-lbl">Sharpe / Sortino</div><div class="kpi-val">${num(m.sharpe_net, 2)} / ${num(m.sortino_net, 2)}</div><div class="kpi-note">Ann Vol: ${pct(m.ann_vol, 1)}</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft)"><div class="kpi-lbl">Max Drawdown</div><div class="kpi-val neg">${pct(m.max_drawdown, 1)}</div><div class="kpi-note">63d Spread: ${signedPct(m.mean_63d_spread, 2)}</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft)"><div class="kpi-lbl">Final Value of INR 1</div><div class="kpi-val">INR ${num(m.final_nav_top, 2)}</div><div class="kpi-note">TRI: INR ${num(m.final_nav_tri, 2)}</div></div>
        </div>
        <div class="chart-box tall" id="simChart"></div>
      </div>`;
    SIRPSCharts.drawLineChart(document.getElementById("simChart"), {
      xLabels: res.curve.map((x) => x.date), regimes: res.curve.map((x) => x.regime), yFormat: (v) => "INR " + Number(v).toFixed(2),
      series: [{ name: `${res.params.model_name} Net`, values: res.curve.map((x) => x.nav_top_net), color: "#3b82f6", width: 2.5 }, { name: "Equal-Weight Universe", values: res.curve.map((x) => x.nav_ew), color: "#64748b", width: 1.7, dash: [4, 3] }, { name: "NIFTY 50 TRI", values: res.curve.map((x) => x.nav_tri), color: "#d97706", width: 2, dash: [6, 3] }],
    });
  }

  ["simModel", "simTopK", "simCost", "simEsg", "simHoldout"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => executeSim(false));
    document.getElementById(id).addEventListener("change", () => executeSim(false));
  });
  document.getElementById("simSaveBtn").onclick = () => executeSim(true);
  document.querySelectorAll(".del-port").forEach((b) => { b.onclick = async () => { await api.del(`/api/portfolios/${b.dataset.id}`); toast("Deleted scenario"); renderSimulator(); }; });
  document.querySelectorAll(".del-watch").forEach((b) => { b.onclick = async () => { await api.del(`/api/watchlist/${b.dataset.id}`); toast("Removed item"); await bootstrapHeader(); renderSimulator(); }; });
  if (state.lastSim) renderSimCard(state.lastSim); else executeSim(false);
}

/* ==================== VIEW 5: RESEARCH PROOF ==================== */
async function renderResearch() {
  const root = document.getElementById("appRoot");
  const res = state.research || await api.get("/api/research");
  state.research = res;
  root.innerHTML = `
    <div class="subpage">
      <div class="page-header">
        <div><h1>Research Proof: Kaggle Experiments &amp; 2026 Holdout</h1><p>Walk-forward metrics, matched BRSR ESG ablation (A' vs B), 100x placebo permutations, and conformal calibration.</p></div>
        <div class="pill-group" id="resTabs">
          <button class="pill-btn ${state.researchTab === "expAB" ? "active" : ""}" data-tab="expAB">ESG Ablation + 2026</button>
          <button class="pill-btn ${state.researchTab === "expA" ? "active" : ""}" data-tab="expA">Exp A &amp; Portfolio</button>
          <button class="pill-btn ${state.researchTab === "expP" ? "active" : ""}" data-tab="expP">100x Placebo &amp; Features</button>
          <button class="pill-btn ${state.researchTab === "expC" ? "active" : ""}" data-tab="expC">Regimes &amp; Conformal 80%</button>
        </div>
      </div>
      <div id="resBody"></div>
    </div>`;
  document.querySelectorAll("#resTabs .pill-btn").forEach((b) => { b.onclick = () => { state.researchTab = b.dataset.tab; renderResearch(); }; });
  const body = document.getElementById("resBody");

  if (state.researchTab === "expA") {
    const expA = (res.exp_a_metrics || []).filter((r) => !r.is_holdout), bt = res.backtest_summary || [], byMod = {};
    const inf = res.statistical_inference || [], rand = res.random_benchmark_test || [], sens = res.portfolio_sensitivity || [];
    const mc = res.model_cards || {};
    expA.forEach((r) => { (byMod[r.model] = byMod[r.model] || []).push(r); });
    const avg = (arr, k) => { const v = arr.map((x) => x[k]).filter((x) => x !== null && Number.isFinite(x)); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    const realSh = rand[0]?.real_top5_sharpe ?? 1.6879, pRandSh = rand.length ? rand.filter((r) => r.rand_sharpe >= realSh).length / rand.length : null;
    const rfFrozen = mc?.frozen_hyperparameters?.RandomForest;
    body.innerHTML = `
      ${rfFrozen ? `<div class="plain-box"><strong>Frozen Hyperparameters (Tuned Strictly on 2015–2018 Dev Split):</strong> <code>RandomForest</code>: <code>n_estimators=${rfFrozen.n_estimators}, max_depth=${rfFrozen.max_depth}, min_samples_leaf=${rfFrozen.min_samples_leaf}, max_features=${rfFrozen.max_features}</code> &middot; Sample: ${mc.n_rows || 7421} rows across ${mc.n_companies || 21} companies (Cutoff: ${mc.data_cutoff || "2026-09-02"}).</div>` : ""}
      <div class="grid-2">
        <div class="card"><div class="card-title">Experiment A (2019–2025 Mean Model Comparison)</div><div class="table-wrap"><table><thead><tr><th class="left">Model</th><th>RMSE</th><th>MAE</th><th>OOS R²</th><th>Dir Acc</th><th>Rank-IC</th></tr></thead><tbody>${Object.keys(byMod).sort().map((m) => `<tr><td class="left"><strong>${m}</strong></td><td>${num(avg(byMod[m], "rmse"), 4)}</td><td>${num(avg(byMod[m], "mae"), 4)}</td><td>${num(avg(byMod[m], "oos_r2"), 4)}</td><td>${pct(avg(byMod[m], "dir_acc"), 1)}</td><td class="${(avg(byMod[m], "rank_ic") || 0) > 0 ? "pos" : ""}">${num(avg(byMod[m], "rank_ic"), 4)}</td></tr>`).join("")}</tbody></table></div></div>
        <div class="card"><div class="card-title">Staggered 21-Day Top-5 Portfolio (@ 30 bps/side)</div><div class="table-wrap"><table><thead><tr><th class="left">Model</th><th>21d Cohorts</th><th>Net CAGR</th><th>TRI CAGR</th><th>Sharpe</th><th>L/S Spread</th></tr></thead><tbody>${bt.map((b) => `<tr><td class="left"><strong>${b.model}</strong></td><td>${b.staggered_21d_cohorts}</td><td class="${(b.cagr_top_net || 0) >= 0 ? "pos" : "neg"}">${pct(b.cagr_top_net, 1)}</td><td>${pct(b.cagr_nifty_tri, 1)}</td><td>${num(b.sharpe_net, 2)}</td><td>${signedPct(b.mean_63d_long_short_spread, 2)}</td></tr>`).join("")}</tbody></table></div></div>
      </div>
      ${rand.length ? `<div class="grid-2"><div class="card"><div class="card-title">1,000 Random Top-5 Benchmark (@ 30 bps/side, Sharpe p = ${num(pRandSh, 3)})</div><p class="card-sub">${rand[0]?.ref_model || "A_RandomForest"} Top-5 Net Sharpe (${num(realSh, 3)}) vs 1,000 random clean-energy portfolios (mean ${num(rand.reduce((a, b) => a + b.rand_sharpe, 0) / rand.length, 3)}).</p><div class="chart-box" id="chartRandPort"></div></div><div class="card"><div class="card-title">Staggered Top-K &times; Cost Friction Sensitivity</div><div class="table-wrap" style="max-height:300px;overflow-y:auto;"><table><thead><tr><th class="left">Model</th><th>Top K</th><th>Cost (bps)</th><th>Net CAGR</th><th>Sharpe</th><th>Max DD</th></tr></thead><tbody>${sens.filter((s) => s.top_k !== 8 || s.cost_bps_one_way <= 30).map((s) => `<tr><td class="left"><strong>${s.model}</strong></td><td>${s.top_k}</td><td>${s.cost_bps_one_way}</td><td class="${(s.cagr_net || 0) >= 0 ? "pos" : "neg"}">${pct(s.cagr_net, 1)}</td><td>${num(s.sharpe_net, 2)}</td><td class="neg">${pct(s.max_drawdown, 1)}</td></tr>`).join("")}</tbody></table></div></div></div>` : ""}
      ${inf.length ? `<div class="card"><div class="card-title">Section 10/13: Clark-West H1, Diebold-Mariano, Holm-Adjusted p &amp; 63d Block Bootstrap</div><div class="table-wrap"><table><thead><tr><th class="left">Comparison</th><th class="left">Test</th><th>Dates</th><th>Effect MSFE</th><th>p (Lag12 / Daily62)</th><th>Holm p</th><th>Rank-IC / Lift</th><th>Boot p (&le;0)</th></tr></thead><tbody>${inf.map((r) => `<tr><td class="left"><strong>${r.comparison}</strong></td><td class="left">${r.test_type}</td><td>${r.n_dates}</td><td>${num(r.effect_msfe, 4)}</td><td>${num(r.p_value, 4)} / ${num(r.p_daily62, 4)}</td><td>${num(r.holm_adjusted_p, 4)}</td><td class="${(r.mean_rank_ic_or_lift || 0) > 0 ? "pos" : "neg"}">${num(r.mean_rank_ic_or_lift, 4)}</td><td><strong>${num(r.ic_boot_p_le0, 3)}</strong></td></tr>`).join("")}</tbody></table></div></div>` : ""}`;
    if (rand.length) SIRPSCharts.drawHistogram(document.getElementById("chartRandPort"), { values: rand.map((r) => r.rand_sharpe), realValue: realSh, realLabel: "Real Top-5 Sharpe", pValue: pRandSh, color: "#10b981" });
  } else if (state.researchTab === "expAB") {
    const ab = (res.exp_ab_comparison || []).filter((r) => !r.is_holdout), ho = res.holdout_2026_metrics || [];
    const fams = Array.from(new Set(ab.map((r) => r.family))).sort();
    const grpAvg = (exp, fam, k) => { const sub = ab.filter((r) => r.experiment === exp && r.family === fam).map((r) => r[k]).filter((v) => v !== null && Number.isFinite(v)); return sub.length ? sub.reduce((a, b) => a + b, 0) / sub.length : null; };
    const abPairs = [];
    ["A_prime", "B", "C"].forEach((exp) => fams.forEach((fam) => {
      abPairs.push({
        label: `${exp === "A_prime" ? "A'" : exp}_${fam}`,
        rmse: grpAvg(exp, fam, "rmse"),
        mae: grpAvg(exp, fam, "mae"),
        oos_r2: grpAvg(exp, fam, "oos_r2"),
        dir_acc: grpAvg(exp, fam, "dir_acc"),
        rank_ic: grpAvg(exp, fam, "rank_ic"),
      });
    }));
    body.innerHTML = `<div class="plain-box"><strong>Protocol Experiments A' (Matched Non-ESG) vs B (+BRSR) vs C (Identity Control):</strong> On 2023Q3–2025Q4 quarterly refits, <code>B_RandomForest</code> outperforms <code>A'</code> on Rank-IC (+0.0562 vs +0.0337, bootstrap p=0.046) and passes 100/100 ESG shuffles on Rank-IC (p=0.000). On strict <strong>2026 Holdout</strong>, primary H1 <code>B_Ridge</code> Clark-West passes (p &lt; 0.032) and <code>B_RandomForest</code> lifts Rank-IC to <strong>+0.0676</strong> (quarterly mean) / <strong>+0.0502</strong> (pooled), while Identity Control <code>C_RandomForest</code> (+0.0584 / +0.0425) shows firm-identity overlap.</div><div class="grid-2"><div class="card"><div class="card-title">2023Q3–2025Q4 Quarterly Refits (Rank-IC: A' vs B vs C)</div><div class="chart-box" id="chartAbNonHo"></div></div><div class="card"><div class="card-title">Strict 2026 Holdout (Rank-IC: A' vs B vs C)</div><div class="chart-box" id="chartAbHo"></div></div></div><div class="grid-2"><div class="card"><div class="card-title">2023Q3–2025Q4 Non-Holdout Model Comparison (Quarterly Mean)</div><div class="table-wrap"><table><thead><tr><th class="left">Model</th><th>RMSE</th><th>MAE</th><th>OOS R²</th><th>Dir Acc</th><th>Rank-IC</th></tr></thead><tbody>${abPairs.map((r) => `<tr><td class="left"><strong>${r.label}</strong></td><td>${num(r.rmse, 4)}</td><td>${num(r.mae, 4)}</td><td>${num(r.oos_r2, 4)}</td><td>${pct(r.dir_acc, 1)}</td><td class="${(r.rank_ic || 0) > 0 ? "pos" : "neg"}">${num(r.rank_ic, 4)}</td></tr>`).join("")}</tbody></table></div></div><div class="card"><div class="card-title">Strict 2026 Holdout Pooled Model Comparison</div><div class="table-wrap"><table><thead><tr><th class="left">Model</th><th>Rows</th><th>RMSE</th><th>MAE</th><th>OOS R²</th><th>Dir Acc</th><th>Rank-IC</th></tr></thead><tbody>${ho.map((r) => `<tr><td class="left"><strong>${r.model}</strong></td><td>${r.n_obs}</td><td>${num(r.rmse, 4)}</td><td>${num(r.mae, 4)}</td><td>${num(r.oos_r2, 4)}</td><td>${pct(r.dir_acc, 1)}</td><td class="${(r.rank_ic || 0) > 0 ? "pos" : "neg"}">${num(r.rank_ic, 4)}</td></tr>`).join("")}</tbody></table></div></div></div>`;
    SIRPSCharts.drawBarChart(document.getElementById("chartAbNonHo"), { categories: fams, yFormat: (v) => Number(v).toFixed(3), groups: [{ name: "A' (No ESG)", values: fams.map((f) => grpAvg("A_prime", f, "rank_ic")), color: "#93c5fd" }, { name: "B (+ BRSR ESG)", values: fams.map((f) => grpAvg("B", f, "rank_ic")), color: "#3b82f6" }, { name: "C (Identity)", values: fams.map((f) => grpAvg("C", f, "rank_ic")), color: "#10b981" }] });
    SIRPSCharts.drawBarChart(document.getElementById("chartAbHo"), { categories: fams, yFormat: (v) => Number(v).toFixed(3), groups: [{ name: "A' (No ESG)", values: fams.map((f) => ho.find((x) => x.model === `A_prime_${f}`)?.rank_ic ?? null), color: "#93c5fd" }, { name: "B (+ BRSR ESG)", values: fams.map((f) => ho.find((x) => x.model === `B_${f}`)?.rank_ic ?? null), color: "#3b82f6" }, { name: "C (Identity)", values: fams.map((f) => ho.find((x) => x.model === `C_${f}`)?.rank_ic ?? null), color: "#10b981" }] });
  } else if (state.researchTab === "expP") {
    const px = res.exp_p_placebo_xgb || [], pr = res.exp_p_placebo_rf || [], fi = (res.feature_importance || []).filter((f) => f.family === "RandomForest").slice(0, 12);
    const realR_ic = pr[0]?.real_b_rank_ic ?? 0.0562, pR_ic = pr.filter((r) => r.placebo_rank_ic >= realR_ic).length / Math.max(1, pr.length);
    const realR_rmse = pr[0]?.real_b_rmse ?? 0.1845, pR_rmse = pr.filter((r) => r.placebo_rmse <= realR_rmse).length / Math.max(1, pr.length);
    body.innerHTML = `<div class="grid-2"><div class="card"><div class="card-title">Experiment P: RandomForest Rank-IC (100 ESG Shuffles)</div><p class="card-sub">Real B_RandomForest beats all 100 within-year ESG permutations on Rank-IC (p = ${num(pR_ic, 3)}).</p><div class="chart-box" id="chartPlaceboIc"></div></div><div class="card"><div class="card-title">Experiment P: RandomForest RMSE (100 ESG Shuffles)</div><p class="card-sub">Real RMSE vs 100 shuffled-ESG placebos (p = ${num(pR_rmse, 3)}).</p><div class="chart-box" id="chartPlaceboRmse"></div></div></div><div class="card"><div class="card-title">Top 12 Predictors in Model B (Blue = Financial, Green = BRSR ESG)</div><div class="chart-box tall" id="chartFiBar"></div></div>`;
    SIRPSCharts.drawHistogram(document.getElementById("chartPlaceboIc"), { values: pr.map((r) => r.placebo_rank_ic), realValue: realR_ic, realLabel: "Real B_RF IC", pValue: pR_ic, color: "#10b981" });
    SIRPSCharts.drawHistogram(document.getElementById("chartPlaceboRmse"), { values: pr.map((r) => r.placebo_rmse), realValue: realR_rmse, realLabel: "Real B_RF RMSE", pValue: pR_rmse, color: "#3b82f6" });
    SIRPSCharts.drawBarChart(document.getElementById("chartFiBar"), { horizontal: true, categories: fi.map((f) => f.feature), yFormat: (v) => Number(v).toFixed(4), groups: [{ name: "Importance", values: fi.map((f) => f.importance), colors: fi.map((f) => f.feature.startsWith("esg_") ? "#10b981" : "#3b82f6") }] });
  } else {
    const reg = (res.exp_c_regime_metrics || []).filter((r) => r.model.startsWith("A_") || r.model === "B_RandomForest"), cov = res.conformal_coverage_report ? res.conformal_coverage_report.filter((c) => c.level === "regime") : (res.conformal_coverage || []), rList = ["Bull", "Neutral", "Bear"];
    body.innerHTML = `<div class="plain-box"><strong>Prediction Reliability &amp; Causal Uncertainty Calibration:</strong> Every 80% confidence band is calibrated strictly using past residuals whose 63-day outcome has already matured (<code>target_end_date &lt; t</code>). <code>A_RandomForest</code> exceeds the 80% target across every regime (Bear <strong>87.1%</strong>, Neutral <strong>84.2%</strong>, Bull <strong>81.7%</strong>). On shorter quarterly ESG history, <code>B_RandomForest</code> achieves <strong>91.1%</strong> in Bear and <strong>83.4%</strong> in Neutral, with finite-sample under-coverage in Bull (<strong>73.8%</strong>).</div><div class="grid-2"><div class="card"><div class="card-title">Regime-Stratified Rank-IC (Causal Start Regime)</div><div class="chart-box" id="chartRegimeBars"></div></div><div class="card"><div class="card-title">Causal 80% Conformal Coverage by Regime (target_end_date &lt; t)</div><div class="table-wrap" style="max-height:320px;overflow-y:auto;"><table><thead><tr><th class="left">Model</th><th class="left">Regime</th><th>Calibrated Obs</th><th>Capture Rate</th><th>Avg Half-Width</th></tr></thead><tbody>${cov.map((c) => `<tr><td class="left"><strong>${c.model}</strong></td><td class="left">${c.group || "All"}</td><td>${c.n_calibrated ?? c.n_obs}</td><td class="${(c.empirical_coverage ?? c.emp_coverage) >= 0.78 ? "pos" : "neg"}">${pct(c.empirical_coverage ?? c.emp_coverage, 1)}</td><td>&plusmn;${pct(c.mean_halfwidth ?? c.avg_halfwidth, 1)}</td></tr>`).join("")}</tbody></table></div></div></div>`;
    SIRPSCharts.drawBarChart(document.getElementById("chartRegimeBars"), { categories: rList, yFormat: (v) => Number(v).toFixed(3), groups: [{ name: "A_RandomForest", values: rList.map((rg) => reg.find((x) => x.model === "A_RandomForest" && x.regime === rg)?.rank_ic ?? null), color: "#3b82f6" }, { name: "B_RandomForest", values: rList.map((rg) => reg.find((x) => x.model === "B_RandomForest" && x.regime === rg)?.rank_ic ?? null), color: "#10b981" }, { name: "A_Ridge", values: rList.map((rg) => reg.find((x) => x.model === "A_Ridge" && x.regime === rg)?.rank_ic ?? null), color: "#7e22ce" }] });
  }
}

/* ==================== VIEW 6: RESEARCH METHODOLOGY & ESG DATA SOURCES ==================== */
async function renderMethodology() {
  const res = state.research || await api.get("/api/research");
  state.research = res;
  const srcSum = res.esg_source_summary || {};
  const ver = srcSum.by_verification || {};
  const extraIndicators = [
    ["esg_coverage_ratio", "BRSR Disclosure Coverage Ratio", "Ratio (0-1)"],
    ["esg_missing_count", "Missing BRSR Indicator Count", "Count (0-8)"],
  ];
  document.getElementById("appRoot").innerHTML = `
    <div class="subpage">
      <div class="page-header">
        <div>
          <h1>Research Methodology &amp; ESG Data Sources</h1>
          <p>Complete empirical design: point-in-time rules, 5-experiment ablation protocol, statistical inference, portfolio friction, and BRSR provenance.</p>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title">1. Target &amp; Ranking Philosophy (63d Excess Return)</div>
          <p>SIRPS predicts <strong>63-trading-day (~1 quarter) log excess return</strong> over the <strong>NIFTY 50 TRI</strong> (Total Return Index): <code>ln(P_t+63 / P_t) - ln(TRI_t+63 / TRI_t)</code>.</p>
          <p style="margin-bottom:0;color:var(--muted);">Because quarterly equity swings (&plusmn;25%+) are noisy, point-estimate OOS R² is often slightly negative while cross-sectional sorting remains valuable: <code>A_RandomForest</code> achieves <strong>+0.0413 Rank-IC</strong> (2019–2025), and adding BRSR lifts quarterly Rank-IC to <strong>+0.0562</strong> (2023–25) and <strong>+0.0676</strong> (2026 Holdout).</p>
        </div>

        <div class="card">
          <div class="card-title">2. Universe Rules &amp; Zero Look-Ahead Discipline</div>
          <p>All <strong>21 NSE clean-energy companies</strong> pass a <strong>252-day listing warm-up</strong> and <strong>&ge; ₹1 Cr median daily liquidity</strong> screen, with strict historical <code>entry_date</code> enforcement (e.g., 2024 IPOs enter only in late 2025/2026).</p>
          <p style="margin-bottom:0;color:var(--muted);">Price forward-fills are capped at <strong>3 trading days</strong>. Every financial statement and BRSR filing enters features only after its <strong>true filing timestamp (+1 trading day buffer)</strong>, paired with 63-day purged walk-forward splits and a sealed <code>2026</code> holdout.</p>
        </div>

        <div class="card">
          <div class="card-title">3. Five-Experiment Design (A, A', B, C, P) &amp; Statistical Proof</div>
          <p>Hyperparameters are tuned and frozen strictly on <strong>2015–2018</strong> (no test peeking). Models then run across: <strong>Exp A</strong> (34 financial/regime features, 2019–2025), <strong>Exp A'</strong> (matched non-ESG baseline, quarterly 2023Q3–2026), <strong>Exp B</strong> (A' + 10 BRSR ESG features), <strong>Exp C Identity Control</strong> (A' + sector dummies + expanding firm mean), and <strong>Exp P</strong> (100 within-year ESG shuffles).</p>
          <p style="margin-bottom:0;color:var(--muted);">Evaluated via one-sided <strong>Clark–West (H1)</strong>, <strong>Diebold–Mariano</strong>, Newey–West HAC SE (<code>max_lag=62</code> days), 63-day block bootstraps, and Holm–Bonferroni correction.</p>
        </div>

        <div class="card">
          <div class="card-title">4. Staggered Portfolio &amp; Causal Conformal Reliability</div>
          <p>Portfolios launch an equal-weight <strong>Top-5 cohort every ~21 trading days</strong>, hold 63 days (~3 active overlapping cohorts averaged), and deduct <strong>30 bps (0.30%)</strong> transaction costs per trade (<code>A_RandomForest</code>: <strong>55.86% net CAGR, 1.688 Sharpe</strong> vs 15.49% NIFTY TRI and 1,000 random Top-5 runs <code>p=0.001</code>).</p>
          <p style="margin-bottom:0;color:var(--muted);">Each forecast carries an <strong>80% causal split-conformal band</strong> calibrated exclusively from past errors whose 63-day outcome has already matured (<code>target_end_date &lt; t</code>).</p>
        </div>
      </div>

      <div class="card" style="margin-bottom:20px;">
        <div class="card-title"><span>5. ESG Data Sources, Extraction Pipeline &amp; Governance Transparency</span><span class="badge badge-esg">${srcSum.total_facts || 576} Structured Facts &middot; ${srcSum.companies_with_facts || 21} Firms</span></div>
        <div class="grid-4" style="margin:12px 0 14px;">
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">SEBI BRSR XBRL (XML)</div><div class="kpi-val" style="font-size:20px;">${srcSum.xbrl_xml_rows ?? 465}</div><div class="kpi-note">Official NSE XBRL regulatory filings</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">Annual Report PDFs</div><div class="kpi-val" style="font-size:20px;">${srcSum.annual_report_pdf_rows ?? 111}</div><div class="kpi-note">Direct PDF table extraction + page refs</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">PDF Audited / Scanned</div><div class="kpi-val pos" style="font-size:20px;">${(ver.PILOT_PDF_AUDIT || 0) + (ver.UNIVERSE_PDF_SCAN || 0)}</div><div class="kpi-note">Pilot Audit (${ver.PILOT_PDF_AUDIT || 53}) + Scan (${ver.UNIVERSE_PDF_SCAN || 58})</div></div>
          <div class="card" style="box-shadow:none;background:var(--surface-soft);padding:12px 14px;"><div class="kpi-lbl">Pending 2nd Reviewer QA</div><div class="kpi-val" style="font-size:20px;color:var(--amber);">${ver.PENDING_SECOND_REVIEWER ?? 465}</div><div class="kpi-note">Openly flagged in DB for 2nd sign-off</div></div>
        </div>
        <p style="font-size:13.5px;color:var(--muted);margin-bottom:14px;">
          Every sustainability row traces back to an exact regulatory filing (<code>source_doc</code>, <code>page</code>, and <code>filed_timestamp</code>) visible inside each firm's <strong>Company Dossier</strong>. Official SEBI BRSR XBRL schemas are joined only after their filing date so models never see disclosures retroactively.
        </p>
        <div class="table-wrap">
          <table>
            <thead><tr><th class="left">Indicator</th><th class="left">Column Key</th><th class="left">Standard Unit</th></tr></thead>
            <tbody>
              ${[...Object.entries(ESG_LABELS), ...extraIndicators.map(([k, l, u]) => [k, [l, u]])].map(([k, [lbl, u]]) => `<tr><td class="left"><strong>${lbl}</strong></td><td class="left"><code>${k}</code></td><td class="left">${u}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    </div>`;
}

async function routeApp() {
  const cleaned = (window.location.hash || "#overview").replace(/^#/, "");
  const [page, arg] = cleaned.split("/");
  const route = ["overview", "weather", "company", "compare", "simulator", "research", "methodology"].includes(page) ? page : "overview";
  state.route = route;
  document.querySelectorAll("#navLinks .nav-link").forEach((b) => { b.classList.toggle("active", b.dataset.route === route); });
  renderCompareBar();
  try {
    if (route === "overview") await renderDiscover();
    else if (route === "weather") await renderWeather();
    else if (route === "company") await renderCompany(arg);
    else if (route === "compare") await renderCompare();
    else if (route === "simulator") await renderSimulator();
    else if (route === "research") await renderResearch();
    else if (route === "methodology") await renderMethodology();
  } catch (err) {
    document.getElementById("appRoot").innerHTML = `<div class="subpage"><div class="card"><h2>Error</h2><p>${err.message}</p></div></div>`;
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  applyTheme(state.theme);
  document.getElementById("themeToggleBtn").onclick = () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
    routeApp();
  };
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) {
      const s = document.getElementById("heroSearchInput");
      if (s) { e.preventDefault(); s.focus(); }
    }
  });
  await bootstrapHeader();
  window.addEventListener("hashchange", routeApp);
  await routeApp();
});
