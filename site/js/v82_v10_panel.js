/* MAVE-Q Production v8.2 (Momentum-Rotation Autopilot) + Research v10 (FAGO feasibility) dashboard panel.
 * Self-contained: fetches ./data/v82_production.json and ./data/v10_research.json and renders inline SVG charts.
 */
(function () {
  "use strict";

  var PRESET_ORDER = ["an_toan", "can_bang", "manh_tay"];
  var state = { v82: null, v10: null, preset: null };

  function el(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function pct(x, d) { return x == null || isNaN(x) ? "–" : (x * 100).toFixed(d == null ? 1 : d) + "%"; }
  function vnd(x) { return x == null || isNaN(x) ? "–" : Math.round(x).toLocaleString("vi-VN") + " ₫"; }
  function cls(x) { return x >= 0 ? "pos" : "neg"; }

  async function fetchJson(url) {
    var r = await fetch(url, { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
    return r.json();
  }

  function kpi(label, value, sub, klass) {
    var v = String(value == null ? "" : value);
    var style = v.length > 14 ? ' style="font-size:15px;word-break:break-word;"' : "";
    return '<div class="glass-card"><div class="kpi-label">' + esc(label) + '</div><div class="kpi-val ' + (klass || "") + '"' + style + ">" +
      esc(v) + '</div><div class="kpi-sub">' + esc(sub || "") + "</div></div>";
  }

  function lineChartSvg(seriesList, height) {
    // seriesList: [{name, color, points: [[dateStr, value], ...]}]; log-scale Y
    var W = 860, H = height || 260, L = 64, R = 12, T = 14, B = 26;
    var all = [];
    seriesList.forEach(function (s) { s.points.forEach(function (p) { if (p[1] > 0) all.push(p); }); });
    if (!all.length) return '<p class="ticket-note">Chưa có dữ liệu.</p>';
    var tMin = Infinity, tMax = -Infinity, vMin = Infinity, vMax = -Infinity;
    all.forEach(function (p) {
      var t = Date.parse(p[0]); var v = Math.log10(p[1]);
      tMin = Math.min(tMin, t); tMax = Math.max(tMax, t); vMin = Math.min(vMin, v); vMax = Math.max(vMax, v);
    });
    if (vMax - vMin < 0.2) { vMax += 0.1; vMin -= 0.1; }
    function x(t) { return L + (t - tMin) / Math.max(1, tMax - tMin) * (W - L - R); }
    function y(v) { return T + (1 - (v - vMin) / (vMax - vMin)) * (H - T - B); }
    var g = ['<svg viewBox="0 0 ' + W + " " + H + '" width="100%" height="' + H + '" role="img">'];
    for (var i = 0; i <= 4; i++) {
      var v = vMin + (vMax - vMin) * i / 4;
      g.push('<line x1="' + L + '" x2="' + (W - R) + '" y1="' + y(v) + '" y2="' + y(v) + '" stroke="currentColor" stroke-opacity="0.12"/>');
      g.push('<text x="' + (L - 6) + '" y="' + (y(v) + 4) + '" font-size="10" text-anchor="end" fill="currentColor" fill-opacity="0.7">' +
        Math.round(Math.pow(10, v)).toLocaleString("vi-VN") + "</text>");
    }
    var y0 = new Date(tMin).getFullYear(), y1 = new Date(tMax).getFullYear();
    for (var yr = y0 + 1; yr <= y1; yr++) {
      var xx = x(Date.parse(yr + "-01-01"));
      g.push('<line x1="' + xx + '" x2="' + xx + '" y1="' + T + '" y2="' + (H - B) + '" stroke="currentColor" stroke-opacity="0.08"/>');
      g.push('<text x="' + xx + '" y="' + (H - 8) + '" font-size="10" text-anchor="middle" fill="currentColor" fill-opacity="0.7">' + yr + "</text>");
    }
    seriesList.forEach(function (s, k) {
      var pts = s.points.filter(function (p) { return p[1] > 0; })
        .map(function (p) { return x(Date.parse(p[0])).toFixed(1) + "," + y(Math.log10(p[1])).toFixed(1); }).join(" ");
      g.push('<polyline fill="none" stroke="' + s.color + '" stroke-width="2" points="' + pts + '"/>');
      g.push('<rect x="' + (L + 10) + '" y="' + (T + 6 + k * 16) + '" width="12" height="4" fill="' + s.color + '"/>');
      g.push('<text x="' + (L + 28) + '" y="' + (T + 11 + k * 16) + '" font-size="11" fill="currentColor">' + esc(s.name) + "</text>");
    });
    g.push("</svg>");
    return g.join("");
  }

  function renderPresetButtons() {
    var box = el("v82-preset-buttons");
    if (!box || !state.v82) return;
    box.innerHTML = PRESET_ORDER.map(function (k) {
      var p = state.v82.presets[k];
      return '<button class="btn v82-preset-btn ' + (k === state.preset ? "btn-primary" : "") + '" data-preset="' + k + '">' +
        esc(p ? p.name_vi : k) + "</button>";
    }).join("");
    box.querySelectorAll(".v82-preset-btn").forEach(function (b) {
      b.addEventListener("click", function () { state.preset = b.getAttribute("data-preset"); renderV82(); });
    });
  }

  function renderV82() {
    var d = state.v82;
    if (!d) return;
    renderPresetButtons();
    var key = state.preset;
    var bt = (d.backtests_100k || {})[key] || {};
    var full = bt.full_2020_2026 || {}, rec = bt.recent_2022_2026 || {};
    var acct = (d.paper_accounts || {})[key] || d.paper_account || {};
    var planAll = (d.plans_by_preset || {})[key] || d.plan || {};
    var gov = planAll.governor || {};
    el("v82-kpis").innerHTML = [
      kpi("Ví giấy hiện tại (" + key + ")", vnd(acct.nav_vnd), "Bắt đầu " + vnd(acct.started_capital_vnd || 100000)),
      kpi("Backtest 2022–2026 (thận trọng)", vnd(rec.final_nav_vnd_from_100k), "CAGR " + pct(rec.cagr) + " · MaxDD " + pct(rec.max_drawdown), cls(rec.cagr)),
      kpi("Backtest 2020–2026 (có bong bóng crypto 2021)", vnd(full.final_nav_vnd_from_100k), "CAGR " + pct(full.cagr) + " · MaxDD " + pct(full.max_drawdown), cls(full.cagr)),
      kpi("Tháng ≥ +20% / Tháng lỗ", pct(rec.pct_months_ge_20pct) + " / " + pct(rec.pct_months_negative), "Tháng tệ nhất " + pct(rec.worst_month)),
      kpi("Bộ điều tốc rủi ro", "Gross " + (gov.gross_exposure == null ? "–" : gov.gross_exposure), "DD-floor ×" + (gov.dd_floor_mult == null ? "–" : gov.dd_floor_mult) + " · Tin tức ×" + (gov.news_throttle == null ? "–" : gov.news_throttle)),
      kpi("Tin tức (chỉ được GIẢM rủi ro)", (d.news || {}).news_regime_tone || "–", ((d.news || {}).headlines_count || 0) + " tin"),
    ].join("");

    var series = [];
    if (full.monthly_nav) series.push({ name: "2020–2026", color: "#2563EB", points: Object.entries(full.monthly_nav) });
    if (rec.monthly_nav) series.push({ name: "2022–2026", color: "#16A34A", points: Object.entries(rec.monthly_nav) });
    el("v82-equity").innerHTML = lineChartSvg(series, 260);

    var tw = planAll.target_weights || {};
    var rows = Object.keys(tw).sort(function (a, b) { return tw[b] - tw[a]; }).map(function (s) {
      return "<tr><td><strong>" + esc(s) + "</strong></td><td>" + pct(tw[s]) + "</td></tr>";
    }).join("");
    el("v82-weights").innerHTML = rows || '<tr><td colspan="2">Giữ tiền mặt (chưa có tài sản đạt xu hướng tăng).</td></tr>';

    var tickets = planAll.tickets || [];
    el("v82-tickets").innerHTML = tickets.length ? tickets.map(function (t) {
      return '<div class="glass-card ticket-card"><div style="display:flex;justify-content:space-between;gap:8px;">' +
        '<strong>' + esc(t.side) + " " + esc(t.symbol) + "</strong><span class=\"pill " + (t.side === "BUY" ? "pill-emerald" : "pill-coral") + '">' +
        vnd(t.notional_vnd) + "</span></div><div class=\"ticket-note\">" + esc(t.display_name) + " · Limit " + vnd(t.limit_price_vnd) +
        " · " + esc(t.units) + " đơn vị · tỷ trọng " + pct(t.current_weight) + " → " + pct(t.target_weight) + "</div><div class=\"ticket-note\">" +
        esc(t.reason_vi) + "</div></div>";
    }).join("") : '<p class="ticket-note">Không có lệnh mới hôm nay (giữ nguyên danh mục, tái cân bằng vào phiên thứ Sáu).</p>';

    var warn = (planAll.warnings || []).map(function (w) { return "<li>" + esc(w) + "</li>"; }).join("");
    el("v82-warnings").innerHTML = warn ? "<ul>" + warn + "</ul>" : "";

    var tb = PRESET_ORDER.map(function (k) {
      var b = (d.backtests_100k || {})[k] || {}; var f = b.full_2020_2026 || {}; var r = b.recent_2022_2026 || {};
      var p = d.presets[k] || {};
      return "<tr" + (k === key ? ' style="font-weight:700"' : "") + "><td>" + esc(p.name_vi || k) + "</td><td>" + vnd(r.final_nav_vnd_from_100k) +
        "</td><td class=\"" + cls(r.cagr) + "\">" + pct(r.cagr) + "</td><td class=\"neg\">" + pct(r.max_drawdown) + "</td><td>" + vnd(f.final_nav_vnd_from_100k) +
        "</td><td class=\"" + cls(f.cagr) + "\">" + pct(f.cagr) + "</td><td class=\"neg\">" + pct(f.max_drawdown) + "</td><td>" + esc(p.description_vi || "") + "</td></tr>";
    }).join("");
    el("v82-preset-table").innerHTML = tb;
    el("v82-honesty").textContent = d.honesty_note_vi || "";
    el("v82-asof").textContent = "Dữ liệu tới " + (d.data_end || "–") + " · cập nhật " + (d.generated_at_utc || "").slice(0, 19).replace("T", " ") + " UTC";
  }

  function renderV10() {
    var d = state.v10;
    if (!d) return;
    var fc = d.feasibility_certificate || {}, wf = (d.walk_forward || {}).oos_stats || {}, ch = d.champion_in_sample || {};
    el("v10-kpis").innerHTML = [
      kpi("Sharpe ròng tốt nhất đạt được", (fc.achieved_net_sharpe || 0).toFixed(2), "Không đòn bẩy, có phí"),
      kpi("Sharpe CẦN cho x10/năm (DD 30%)", ((fc.frontier || [])[2] || {}).required_sharpe_10x_year, "Grossman–Zhou: √(2·ln10/0.3)", "neg"),
      kpi("Walk-forward OOS 2022–2026", vnd(wf.final_nav_vnd_from_100k), "CAGR " + pct(wf.cagr) + " · MaxDD " + pct(wf.max_drawdown), cls(wf.cagr)),
      kpi("In-sample tốt nhất (lạc quan)", vnd(ch.final_nav_vnd_from_100k), esc(ch.config_id) + " · CAGR " + pct(ch.cagr)),
      kpi("CSCV PBO (42 cấu hình)", ((d.cscv_pbo || {}).pbo == null ? "–" : d.cscv_pbo.pbo.toFixed(3)), "Xác suất overfit backtest"),
      kpi("Mục tiêu x10/năm khả thi?", fc.target_feasible_with_dd_50pct ? "CÓ" : "KHÔNG", "Kể cả chấp nhận sụt giảm 50%", fc.target_feasible_with_dd_50pct ? "pos" : "neg"),
    ].join("");
    el("v10-frontier").innerHTML = (fc.frontier || []).map(function (r) {
      return "<tr><td>" + pct(r.dd_budget, 0) + "</td><td>" + r.required_sharpe_20pct_month.toFixed(2) + "</td><td>" +
        r.required_sharpe_10x_year.toFixed(2) + "</td><td>" + r.max_yearly_multiple_at_achieved_sharpe.toFixed(2) + "×</td></tr>";
    }).join("");
    var orc = (d.hindsight_oracles || {}).best_single_asset_each_year || {};
    el("v10-oracle").innerHTML = Object.keys(orc).map(function (y) {
      return "<tr><td>" + y + "</td><td>" + esc(orc[y].symbol) + "</td><td class=\"" + (orc[y].multiple >= 10 ? "pos" : "") + "\">" + orc[y].multiple.toFixed(2) + "×</td></tr>";
    }).join("");
    el("v10-leaderboard").innerHTML = (d.leaderboard_top12 || []).map(function (r) {
      return "<tr><td class=\"mono\">" + esc(r.config_id) + "</td><td>" + vnd(r.final_nav_vnd_from_100k) + "</td><td class=\"" + cls(r.cagr) + "\">" +
        pct(r.cagr) + "</td><td class=\"neg\">" + pct(r.max_drawdown) + "</td><td>" + r.net_sharpe.toFixed(2) + "</td><td>" + r.dsr.toFixed(3) +
        "</td><td>" + pct(r.pct_months_ge_20pct) + "</td></tr>";
    }).join("");
    el("v10-walkforward").innerHTML = ((d.walk_forward || {}).picks || []).map(function (p) {
      return "<tr><td>" + p.year + "</td><td class=\"mono\">" + esc(p.selected) + "</td><td class=\"" + cls(p.oos_return) + "\">" + pct(p.oos_return) + "</td></tr>";
    }).join("");
    var series = [];
    if (d.champion_monthly_nav) series.push({ name: "In-sample champion", color: "#9333EA", points: Object.entries(d.champion_monthly_nav).map(function (e) { return [e[0], e[1] * 100000]; }) });
    if (d.walk_forward_monthly_nav) series.push({ name: "Walk-forward OOS (trung thực)", color: "#EA580C", points: Object.entries(d.walk_forward_monthly_nav).map(function (e) { return [e[0], e[1] * 100000]; }) });
    el("v10-equity").innerHTML = lineChartSvg(series, 240);
  }

  async function boot() {
    if (!el("screen-v82")) return;
    try {
      state.v82 = await fetchJson("./data/v82_production.json");
      state.preset = state.v82.preset_selected || "can_bang";
      renderV82();
    } catch (e) {
      el("v82-kpis").innerHTML = '<p class="ticket-note">Chưa có dữ liệu v8.2: chạy <code>python scripts/run_v82_production.py --all-presets</code>.</p>';
    }
    try {
      state.v10 = await fetchJson("./data/v10_research.json");
      renderV10();
    } catch (e) {
      el("v10-kpis").innerHTML = '<p class="ticket-note">Chưa có dữ liệu v10: chạy <code>python experiments/run_v10_research.py</code>.</p>';
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
