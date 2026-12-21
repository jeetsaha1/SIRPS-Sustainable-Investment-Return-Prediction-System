/* Theme-Aware HiDPI Canvas Charting Library with Hover Tooltips */

window.SIRPSCharts = (() => {
  function themeColors() {
    const cs = getComputedStyle(document.documentElement);
    return {
      grid: (cs.getPropertyValue("--chart-grid") || "#e5e7eb").trim(),
      axis: (cs.getPropertyValue("--chart-axis") || "#64748b").trim(),
      zero: (cs.getPropertyValue("--chart-zero") || "#475569").trim(),
      text: (cs.getPropertyValue("--text") || "#08080a").trim(),
      muted: (cs.getPropertyValue("--muted") || "#5a5a66").trim(),
      barBg: (cs.getPropertyValue("--border-strong") || "#cbd5e1").trim(),
    };
  }

  function setupCanvas(container) {
    container.innerHTML = "";
    const canvas = document.createElement("canvas");
    const tooltip = document.createElement("div");
    tooltip.className = "chart-tooltip";
    container.appendChild(canvas);
    container.appendChild(tooltip);

    const rect = container.getBoundingClientRect();
    const w = Math.max(320, rect.width || container.clientWidth || 680);
    const h = Math.max(220, rect.height || container.clientHeight || 290);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    return { canvas, tooltip, ctx, w, h, tc: themeColors() };
  }

  function fmtNum(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
    return Number(v).toFixed(digits) + suffix;
  }

  function drawLineChart(container, cfg) {
    const { canvas, tooltip, ctx, w, h, tc } = setupCanvas(container);
    const pad = { l: 58, r: 18, t: 28, b: 34 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const labels = cfg.xLabels || [];
    const n = labels.length;
    if (n < 2) {
      ctx.fillStyle = tc.muted;
      ctx.font = "13px Inter, sans-serif";
      ctx.fillText("Not enough observations to plot chart.", 24, 48);
      return;
    }

    let ymin = Infinity, ymax = -Infinity;
    const allArrays = [];
    (cfg.series || []).forEach((s) => allArrays.push(s.values || []));
    (cfg.bands || []).forEach((b) => { allArrays.push(b.lower || []); allArrays.push(b.upper || []); });
    allArrays.forEach((arr) => {
      for (const v of arr) {
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          if (v < ymin) ymin = v;
          if (v > ymax) ymax = v;
        }
      }
    });
    if (!Number.isFinite(ymin) || !Number.isFinite(ymax)) { ymin = 0; ymax = 1; }
    if (Math.abs(ymax - ymin) < 1e-9) { ymin -= 0.1; ymax += 0.1; }
    const span = ymax - ymin;
    ymin -= span * 0.07;
    ymax += span * 0.08;

    const xPos = (i) => pad.l + (i / (n - 1)) * pw;
    const yPos = (v) => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

    function render(hoverIdx = -1) {
      ctx.clearRect(0, 0, w, h);

      if (cfg.regimes && cfg.regimes.length === n) {
        const colors = { Bull: "rgba(16,185,129,0.10)", Neutral: "rgba(245,158,11,0.10)", Bear: "rgba(239,68,68,0.11)" };
        const step = pw / (n - 1);
        for (let i = 0; i < n; i++) {
          const c = colors[cfg.regimes[i]];
          if (c) {
            ctx.fillStyle = c;
            ctx.fillRect(xPos(i) - step * 0.5, pad.t, step + 0.6, ph);
          }
        }
      }

      ctx.strokeStyle = tc.grid;
      ctx.lineWidth = 1;
      ctx.fillStyle = tc.axis;
      ctx.font = "11px Inter, sans-serif";
      for (let t = 0; t <= 5; t++) {
        const val = ymin + (t / 5) * (ymax - ymin);
        const y = yPos(val);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(cfg.yFormat ? cfg.yFormat(val) : fmtNum(val, 2), pad.l - 7, y + 4);
      }

      if (cfg.zeroLine && ymin < 0 && ymax > 0) {
        const y0 = yPos(0);
        ctx.save();
        ctx.strokeStyle = tc.zero;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + pw, y0); ctx.stroke();
        ctx.restore();
      }

      ctx.textAlign = "center";
      ctx.fillStyle = tc.axis;
      for (let t = 0; t <= 4; t++) {
        const idx = Math.round((t / 4) * (n - 1));
        ctx.fillText(String(labels[idx]).slice(0, 10), xPos(idx), h - 10);
      }

      (cfg.bands || []).forEach((b) => {
        ctx.save();
        ctx.fillStyle = b.color || "rgba(20, 110, 245, 0.14)";
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < n; i++) {
          const u = b.upper[i];
          if (u === null || u === undefined || !Number.isFinite(u)) continue;
          if (!started) { ctx.moveTo(xPos(i), yPos(u)); started = true; }
          else ctx.lineTo(xPos(i), yPos(u));
        }
        for (let i = n - 1; i >= 0; i--) {
          const l = b.lower[i];
          if (l === null || l === undefined || !Number.isFinite(l)) continue;
          ctx.lineTo(xPos(i), yPos(l));
        }
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      });

      let lx = pad.l;
      (cfg.series || []).forEach((s) => {
        ctx.save();
        ctx.strokeStyle = s.color || "#146ef5";
        ctx.lineWidth = s.width || 2;
        if (s.dash) ctx.setLineDash(s.dash);
        ctx.beginPath();
        let penDown = false;
        for (let i = 0; i < n; i++) {
          const v = s.values[i];
          if (v === null || v === undefined || !Number.isFinite(v)) { penDown = false; continue; }
          const x = xPos(i), y = yPos(v);
          if (!penDown) { ctx.moveTo(x, y); penDown = true; }
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();

        ctx.fillStyle = s.color || "#146ef5";
        ctx.fillRect(lx, 8, 12, 3);
        ctx.fillStyle = tc.text;
        ctx.font = "11px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(s.name, lx + 16, 13);
        lx += ctx.measureText(s.name).width + 32;
      });

      if (hoverIdx >= 0 && hoverIdx < n) {
        const hx = xPos(hoverIdx);
        ctx.save();
        ctx.strokeStyle = tc.axis;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
        ctx.restore();

        (cfg.series || []).forEach((s) => {
          const v = s.values[hoverIdx];
          if (v !== null && v !== undefined && Number.isFinite(v)) {
            ctx.fillStyle = s.color || "#146ef5";
            ctx.beginPath(); ctx.arc(hx, yPos(v), 4, 0, Math.PI * 2); ctx.fill();
          }
        });
      }
    }

    render(-1);

    canvas.addEventListener("mousemove", (ev) => {
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left;
      const frac = Math.max(0, Math.min(1, (mx - pad.l) / pw));
      const idx = Math.round(frac * (n - 1));
      render(idx);

      let html = `<div><strong>${labels[idx]}</strong>`;
      if (cfg.regimes && cfg.regimes[idx]) html += ` &middot; ${cfg.regimes[idx]}`;
      html += `</div>`;
      (cfg.series || []).forEach((s) => {
        const v = s.values[idx];
        const formatted = cfg.yFormat ? cfg.yFormat(v) : fmtNum(v, 3);
        html += `<div style="color:#e2e8f0"><span style="color:${s.color}">&#9632;</span> ${s.name}: <strong>${formatted}</strong></div>`;
      });
      if (cfg.bands && cfg.bands.length) {
        const b = cfg.bands[0];
        const lo = b.lower?.[idx], hi = b.upper?.[idx];
        if (lo !== null && lo !== undefined && hi !== null && hi !== undefined && Number.isFinite(lo) && Number.isFinite(hi)) {
          const fLo = cfg.yFormat ? cfg.yFormat(lo) : fmtNum(lo, 3);
          const fHi = cfg.yFormat ? cfg.yFormat(hi) : fmtNum(hi, 3);
          html += `<div style="color:#93c5fd">80% Conformal CI: <strong>[${fLo} .. ${fHi}]</strong></div>`;
        }
      }
      if (typeof cfg.tooltipExtra === "function") {
        const extra = cfg.tooltipExtra(idx);
        if (extra) html += extra;
      }
      tooltip.innerHTML = html;
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(w - 195, Math.max(8, xPos(idx) + 12)) + "px";
      tooltip.style.top = "34px";
    });
    canvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; render(-1); });
  }

  function drawBarChart(container, cfg) {
    const { canvas, tooltip, ctx, w, h, tc } = setupCanvas(container);
    const cats = cfg.categories || [];
    const groups = cfg.groups || [];
    const n = cats.length;
    if (!n || !groups.length) return;

    if (cfg.horizontal) {
      const pad = { l: 175, r: 26, t: 14, b: 26 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      const vals = groups[0].values;
      const colors = groups[0].colors || vals.map(() => "#146ef5");
      const vmax = Math.max(0.01, ...vals.filter((x) => Number.isFinite(x)));
      const rowH = ph / n;

      vals.forEach((v, i) => {
        const y = pad.t + i * rowH;
        const bw = (Math.max(0, v) / vmax) * pw;
        ctx.fillStyle = colors[i];
        ctx.fillRect(pad.l, y + 3, bw, Math.max(6, rowH - 7));
        ctx.fillStyle = tc.text;
        ctx.font = "11px Inter, sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(cats[i], pad.l - 8, y + rowH * 0.62);
        ctx.textAlign = "left";
        ctx.fillStyle = tc.muted;
        ctx.fillText(cfg.yFormat ? cfg.yFormat(v) : fmtNum(v, 4), pad.l + bw + 5, y + rowH * 0.62);
      });
      return;
    }

    const pad = { l: 54, r: 16, t: 28, b: 36 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    let ymin = 0, ymax = 0;
    groups.forEach((g) => g.values.forEach((v) => {
      if (v !== null && Number.isFinite(v)) { if (v < ymin) ymin = v; if (v > ymax) ymax = v; }
    }));
    const padSpan = Math.max(0.02, (ymax - ymin) * 0.12);
    if (ymin < 0) ymin -= padSpan;
    ymax += padSpan;
    const yPos = (v) => pad.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

    ctx.strokeStyle = tc.grid;
    ctx.fillStyle = tc.axis;
    ctx.font = "11px Inter, sans-serif";
    for (let t = 0; t <= 4; t++) {
      const val = ymin + (t / 4) * (ymax - ymin);
      const y = yPos(val);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(cfg.yFormat ? cfg.yFormat(val) : fmtNum(val, 3), pad.l - 6, y + 4);
    }

    const y0 = yPos(0);
    ctx.strokeStyle = tc.zero;
    ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + pw, y0); ctx.stroke();

    const slotW = pw / n;
    const barW = Math.min(34, (slotW * 0.72) / groups.length);
    const barBoxes = [];

    cats.forEach((cat, i) => {
      const cx = pad.l + slotW * (i + 0.5);
      const startX = cx - (groups.length * barW) / 2;
      groups.forEach((g, gi) => {
        const v = g.values[i];
        if (v === null || !Number.isFinite(v)) return;
        const bx = startX + gi * barW + 1;
        const yv = yPos(v);
        const top = Math.min(y0, yv);
        const bh = Math.max(2, Math.abs(yv - y0));
        ctx.fillStyle = g.color;
        ctx.fillRect(bx, top, Math.max(4, barW - 2), bh);
        barBoxes.push({ x: bx, y: top, w: barW, h: bh, cat, group: g.name, val: v });
      });
      ctx.fillStyle = tc.text;
      ctx.textAlign = "center";
      ctx.font = "11.5px Inter, sans-serif";
      ctx.fillText(cat, cx, h - 12);
    });

    let lx = pad.l;
    groups.forEach((g) => {
      ctx.fillStyle = g.color; ctx.fillRect(lx, 7, 10, 10);
      ctx.fillStyle = tc.text; ctx.textAlign = "left";
      ctx.fillText(g.name, lx + 14, 16);
      lx += ctx.measureText(g.name).width + 28;
    });

    canvas.addEventListener("mousemove", (ev) => {
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const hit = barBoxes.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
      if (!hit) { tooltip.style.display = "none"; return; }
      tooltip.innerHTML = `<strong>${hit.cat}</strong> &middot; ${hit.group}: <strong>${cfg.yFormat ? cfg.yFormat(hit.val) : fmtNum(hit.val, 4)}</strong>`;
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(w - 180, mx + 10) + "px";
      tooltip.style.top = Math.max(10, my - 28) + "px";
    });
    canvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
  }

  function drawHistogram(container, cfg) {
    const { ctx, w, h, tc } = setupCanvas(container);
    const vals = (cfg.values || []).filter((v) => v !== null && Number.isFinite(v));
    if (!vals.length) return;
    const pad = { l: 42, r: 16, t: 28, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const minV = Math.min(...vals, cfg.realValue);
    const maxV = Math.max(...vals, cfg.realValue);
    const lo = minV - (maxV - minV) * 0.08;
    const hi = maxV + (maxV - minV) * 0.08;
    const bins = 14;
    const counts = new Array(bins).fill(0);
    vals.forEach((v) => {
      const b = Math.min(bins - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * bins)));
      counts[b]++;
    });
    const maxC = Math.max(1, ...counts);
    const bw = pw / bins;

    counts.forEach((c, i) => {
      const bh = (c / maxC) * ph;
      ctx.fillStyle = tc.barBg;
      ctx.fillRect(pad.l + i * bw + 1, pad.t + ph - bh, Math.max(2, bw - 2), bh);
    });

    const rx = pad.l + ((cfg.realValue - lo) / (hi - lo)) * pw;
    ctx.save();
    ctx.strokeStyle = cfg.color || "#146ef5";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(rx, pad.t); ctx.lineTo(rx, pad.t + ph); ctx.stroke();
    ctx.restore();

    ctx.fillStyle = cfg.color || "#146ef5";
    ctx.font = "bold 11.5px Inter, sans-serif";
    ctx.textAlign = rx > w * 0.62 ? "right" : "left";
    ctx.fillText(`${cfg.realLabel}: ${fmtNum(cfg.realValue, 4)} (p=${fmtNum(cfg.pValue, 3)})`, rx + (rx > w * 0.62 ? -6 : 6), pad.t + 14);

    ctx.fillStyle = tc.axis;
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    for (let t = 0; t <= 4; t++) {
      const val = lo + (t / 4) * (hi - lo);
      ctx.fillText(fmtNum(val, 4), pad.l + (t / 4) * pw, h - 10);
    }
  }

  return { drawLineChart, drawBarChart, drawHistogram };
})();
