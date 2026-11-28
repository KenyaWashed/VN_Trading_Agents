/**
 * MAVE-Q v7 Frontend Terminal App (`TradingView Lightweight Charts` + Static/Local Dual Mode + VI/EN i18n)
 */
(function () {
  "use strict";

  var state = {
    lang: "vi",
    activeSymbol: "FPT",
    activeTicket: null,
    meta: null,
    candlesData: null,
    arenaData: null,
    signalsData: null,
    evolutionData: null,
    tvChart: null,
    serverOnline: false,
    authToken: localStorage.getItem("mqv7_token") || "",
    currentUser: null,
    latestOrder: null
  };

  var I18N = {
    vi: {
      disclaimer: "Research Topic / Production Paper-Trading Prototype — 100% Tài Khoản Ảo VNĐ (Không Đấu Nối Lệnh Thật / Không Tư Vấn Đầu Tư).",
      subtitle: "Lệnh Khung Entry / Trần Trên / Trần Dưới (T+2.5) • Nhịp Sinh Học Tự Học Cuối Tuần CPCV PBO < 0.15",
      tabSignals: "1. Tín Hiệu Khung & Tài Khoản 1 Tỷ",
      tabChart: "2. Biểu Đồ Nến TradingView",
      tabArena: "3. Đấu Trường 10 Bots Live",
      tabBacktest: "4. Backtest Trình Duyệt (<50ms)",
      tabEvolution: "5. Tự Học Cuối Tuần & NAS",
      tabBilling: "6. Tài Khoản & Thanh Toán",
      ticketsHeading: "Phiếu Lệnh Khung Chuẩn ChoBot (Click thẻ để soi nến TradingView)",
      holdingsHeading: "Danh Mục Đang Nắm Giữ & Trạng Thái Khóa Thanh Toán T+2.5",
      arenaHeading: "Bảng Xếp Hạng Đấu Trường 10 AI / Algo Trading Bots (Tài Khoản Ảo 1 Tỷ VNĐ)",
      regimesHeading: "Thực Nghiệm Đối Chứng Dữ Liệu Thật Việt Nam (2019–2026)",
      tradesHeading: "Lịch Sử Khớp Lệnh Khung Gần Nhất (MAVE-Q v7)",
      btControls: "Tham Số Backtest T+2.5 (<50ms)",
      btnRunBt: "Chạy Backtest Ngay",
      weeklyHeading: "Nhật Ký AI Tự Học Cuối Tuần & Cổng Thăng Cấp CPCV PBO < 0.15",
      nasHeading: "Attention-NAS (8 Đơn Vị: DiffAttn, MLA, G-DCA, GLA, Hypersphere, CrossStock, Mamba2, KAN)",
      btnRunDaily: "Cập Nhật Phiên Hôm Nay",
      btnRunWeekend: "Tự Học Cuối Tuần",
      authHeading: "Đăng Ký / Đăng Nhập Tài Khoản",
      btnRegister: "Đăng Ký",
      btnLogin: "Đăng Nhập",
      billingHeading: "Gói Nâng Cấp & Tạo Mã Thanh Toán VietQR / PayOS",
      billingDisclaimer: "Thanh toán thật cần cấu hình biến môi trường merchant của chủ hệ thống trong .env (VIETQR_BANK_BIN, VIETQR_ACCOUNT_NO, PAYOS_CHECKSUM_KEY). Mặc định chạy chế độ Sandbox an toàn."
    },
    en: {
      disclaimer: "Research Topic / Production Paper-Trading Prototype — 100% Virtual VND Account (Zero Live Brokerage Routing — Not Investment Advice).",
      subtitle: "ChoBot-Style Entry / Upper TP / Lower SL Brackets (T+2.5) • Weekend Circadian Self-Improvement (CPCV PBO < 0.15)",
      tabSignals: "1. Signal Brackets & 1B VND Wallet",
      tabChart: "2. TradingView Candlestick Chart",
      tabArena: "3. 10-Bot Live Arena",
      tabBacktest: "4. In-Browser Backtest (<50ms)",
      tabEvolution: "5. Weekend Self-Improve & NAS",
      tabBilling: "6. Account & Billing (VietQR)",
      ticketsHeading: "ChoBot-Style Bracket Tickets (Click card to inspect on TradingView Chart)",
      holdingsHeading: "Open Virtual Holdings & VSDC T+2.5 Settlement Lock Status",
      arenaHeading: "10 AI / Algo Trading Bots Virtual 1B VND Arena Leaderboard",
      regimesHeading: "Empirical Vietnam Real-Market Benchmark (2019–2026)",
      tradesHeading: "Recent Executed Bracket Trades (MAVE-Q v7)",
      btControls: "T+2.5 Bracket Backtest Parameters (<50ms)",
      btnRunBt: "Run Backtest Now",
      weeklyHeading: "Weekend Circadian Self-Improvement Digest & CPCV PBO < 0.15 Promotion Gate",
      nasHeading: "Attention-NAS (8 Units: DiffAttn, MLA, G-DCA, GLA, Hypersphere, CrossStock, Mamba2, KAN)",
      btnRunDaily: "Run Daily Cycle",
      btnRunWeekend: "Run Weekend Self-Improve",
      authHeading: "Register / Login Account",
      btnRegister: "Register",
      btnLogin: "Login",
      billingHeading: "Subscription Tiers & Self-Hosted VietQR / PayOS Checkout",
      billingDisclaimer: "Live payments require owner merchant secrets in .env (VIETQR_BANK_BIN, VIETQR_ACCOUNT_NO, PAYOS_CHECKSUM_KEY). Defaults safely to Sandbox Mode."
    }
  };

  function fmtVnd(val) {
    return Number(val || 0).toLocaleString("en-US");
  }

  function applyI18n() {
    var dict = I18N[state.lang];
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      var k = el.getAttribute("data-i18n");
      if (dict[k]) el.textContent = dict[k];
    });
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === tabName);
    });
    document.querySelectorAll(".screen").forEach(function (sec) {
      sec.classList.toggle("active", sec.id === "screen-" + tabName);
    });
    if (tabName === "chart") renderTradingViewChart(state.activeSymbol, state.activeTicket);
    if (tabName === "arena") renderArenaEquityChart();
  }

  async function fetchJsonSafe(url) {
    var res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status + " for " + url);
    return res.json();
  }

  async function detectServerMode() {
    try {
      var res = await fetch("./api/status", { cache: "no-store" });
      if (res.ok) {
        state.serverOnline = true;
        var pill = document.getElementById("server-mode-pill");
        pill.textContent = "Local Control API Active";
        pill.className = "pill pill-emerald";
        document.getElementById("btn-run-daily").style.display = "inline-flex";
        document.getElementById("btn-run-weekend").style.display = "inline-flex";
        await loadBillingScreen();
      } else {
        renderBillingStaticFallback();
      }
    } catch (_e) {
      renderBillingStaticFallback();
    }
  }

  function renderBillingStaticFallback() {
    var grid = document.getElementById("billing-plans-grid");
    if (!grid) return;
    grid.innerHTML =
      '<div class="glass-card"><strong>Free Paper-Trading</strong><p class="ticket-note">Active on GitHub Pages static mode. Deploy via Docker/Render (`Dockerfile`, `render.yaml`) to enable SQLite auth + VietQR webhooks.</p></div>';
  }

  async function loadBillingScreen() {
    if (!state.serverOnline) return;
    var pRes = await fetchJsonSafe("./api/billing/plans");
    var plans = pRes.plans || [];
    if (state.authToken) {
      var meRes = await fetch("./api/auth/me", { headers: { Authorization: "Bearer " + state.authToken } });
      if (meRes.ok) {
        var meJson = await meRes.json();
        state.currentUser = meJson.user;
      } else {
        state.authToken = "";
        localStorage.removeItem("mqv7_token");
      }
    }
    var banner = document.getElementById("auth-status-banner");
    var outBtn = document.getElementById("btn-auth-logout");
    if (state.currentUser) {
      banner.textContent = state.currentUser.email + " | Tier: " + state.currentUser.tier;
      banner.className = "pill pill-emerald";
      outBtn.style.display = "inline-flex";
    } else {
      banner.textContent = "Guest (Paper-Trading Free)";
      banner.className = "pill pill-blue";
      outBtn.style.display = "none";
    }
    var grid = document.getElementById("billing-plans-grid");
    grid.innerHTML = plans.map(function (pl) {
      return (
        '<div class="glass-card">' +
        '<div class="ticket-head"><strong>' + pl.name_vi + '</strong><span class="pill pill-emerald">' + fmtVnd(pl.amount_vnd) + " ₫</span></div>" +
        '<div class="ticket-note">' + (pl.features || []).join(" &bull; ") + "</div>" +
        (pl.amount_vnd > 0 ? '<button class="btn btn-primary btn-buy-plan" data-plan="' + pl.plan_id + '" style="margin-top:8px;">Tạo Mã VietQR</button>' : "") +
        "</div>"
      );
    }).join("");
    grid.querySelectorAll(".btn-buy-plan").forEach(function (btn) {
      btn.addEventListener("click", async function () {
        if (!state.authToken) {
          document.getElementById("auth-msg").textContent = "Vui lòng đăng ký hoặc đăng nhập trước khi tạo đơn hàng.";
          return;
        }
        var planId = btn.getAttribute("data-plan");
        var resp = await fetch("./api/billing/create-order", {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: "Bearer " + state.authToken },
          body: JSON.stringify({ plan_id: planId, provider: "vietqr" })
        });
        var ordJson = await resp.json();
        if (ordJson.ok && ordJson.order) {
          state.latestOrder = ordJson.order;
          document.getElementById("billing-order-preview").style.display = "block";
          document.getElementById("billing-order-info").textContent =
            "Order: " + ordJson.order.order_code + " | Amount: " + fmtVnd(ordJson.order.amount_vnd) + " VND | Status: " + ordJson.order.status;
          document.getElementById("billing-qr-img").src = ordJson.order.qr_url;
        }
      });
    });
  }

  function renderSignalsScreen() {
    var arena = state.arenaData || {};
    var sigs = state.signalsData || {};
    var v7Row = (arena.leaderboard || []).find(function (r) { return r.bot_name === "MAVE-Q_v7"; }) || {};
    var kpiEl = document.getElementById("v7-kpis");
    var counts = v7Row.event_counts || {};
    var kpis = [
      { label: "Virtual NAV (MAVE-Q v7)", val: fmtVnd(v7Row.nav_vnd || 1000000000) + " ₫", sub: "Initial 1,000,000,000 ₫" },
      { label: "Total Return / Sharpe", val: (v7Row.total_return_pct || 0) + "%", sub: "Sharpe " + (v7Row.net_sharpe || 0) + " | MaxDD " + (v7Row.max_drawdown_pct || 0) + "%" },
      { label: "Cash Balance", val: fmtVnd(v7Row.cash_vnd || 1000000000) + " ₫", sub: "Win Rate " + (v7Row.win_rate_pct || 0) + "% (" + (v7Row.trades_closed || 0) + " exits)" },
      { label: "FOMO Gaps Blocked / T+2.5", val: (counts.CANCELLED_FOMO_GAP || 0) + " / " + (counts.LOCKED_T25 || 0), sub: "Floor Trapped: " + (counts.FLOOR_TRAPPED || 0) },
      { label: "Active Cell Genome", val: (sigs.genome_id || "v7_hyb").slice(0, 22), sub: "Session: " + (sigs.as_of_date || "-") }
    ];
    kpiEl.innerHTML = kpis.map(function (k) {
      return '<div class="glass-card"><div class="kpi-label">' + k.label + '</div><div class="kpi-val">' + k.val + '</div><div class="kpi-sub">' + k.sub + "</div></div>";
    }).join("");

    document.getElementById("sha256-badge").textContent = sigs.sha256_seal ? ("SHA-256: " + sigs.sha256_seal.slice(0, 24) + "...") : "";

    var grid = document.getElementById("signals-cards-grid");
    var tickets = sigs.v7_tickets || [];
    if (!tickets.length) {
      grid.innerHTML = '<div class="ticket-note">No active BUY_BRACKET tickets (Epistemic Abstention Cash Mode or pending sync).</div>';
    } else {
      grid.innerHTML = tickets.map(function (t, i) {
        return (
          '<div class="ticket-card" data-tidx="' + i + '">' +
          '<div class="ticket-head">' +
          '<span class="sym-title">' + t.symbol + '</span>' +
          '<span class="pill pill-blue">' + t.action + ' &bull; R:R ' + Number(t.risk_reward_ratio).toFixed(2) + ' &bull; ' + t.confidence_pct + '%</span>' +
          "</div>" +
          '<div class="bracket-boxes">' +
          '<div class="bbox bbox-entry"><small>Entry Zone</small><strong>' + fmtVnd(t.entry_low) + ' - ' + fmtVnd(t.entry_high) + "</strong></div>" +
          '<div class="bbox bbox-tp"><small>Trần Trên TP1/TP2</small><strong>' + fmtVnd(t.tp1_price) + ' / ' + fmtVnd(t.tp2_price) + "</strong></div>" +
          '<div class="bbox bbox-sl"><small>Trần Dưới Hard SL</small><strong>' + fmtVnd(t.stop_loss_price) + "</strong></div>" +
          "</div>" +
          '<div class="ticket-note">' + (t.veteran_rationale_vi || "") + "</div>" +
          "</div>"
        );
      }).join("");
      grid.querySelectorAll(".ticket-card").forEach(function (card) {
        card.addEventListener("click", function () {
          var idx = Number(card.getAttribute("data-tidx"));
          var tk = tickets[idx];
          if (tk) {
            state.activeSymbol = tk.symbol;
            state.activeTicket = tk;
            document.getElementById("chart-symbol-select").value = tk.symbol;
            switchTab("chart");
          }
        });
      });
    }

    var tbody = document.querySelector("#open-positions-table tbody");
    var openPos = arena.open_positions_v7 || [];
    tbody.innerHTML = openPos.length ? openPos.map(function (p) {
      var cls = p.unrealized_pct >= 0 ? "pos" : "neg";
      var badge = p.settlement_stage === "AVAILABLE_T25" ? "pill-emerald" : "pill-amber";
      return (
        "<tr>" +
        '<td class="mono"><strong>' + p.symbol + "</strong></td>" +
        '<td class="mono">' + fmtVnd(p.shares) + "</td>" +
        '<td class="mono">' + fmtVnd(p.available_shares) + "</td>" +
        '<td class="mono">' + fmtVnd(p.avg_entry) + "</td>" +
        '<td class="mono">' + fmtVnd(p.last_close) + "</td>" +
        '<td class="mono ' + cls + '">' + (p.unrealized_pct >= 0 ? "+" : "") + p.unrealized_pct + "%</td>" +
        '<td class="mono">' + fmtVnd(p.tp1_price) + "</td>" +
        '<td class="mono">' + fmtVnd(p.tp2_price) + "</td>" +
        '<td class="mono">' + fmtVnd(p.stop_loss_price) + "</td>" +
        '<td><span class="pill ' + badge + '">' + p.settlement_stage + "</span></td>" +
        "</tr>"
      );
    }).join("") : '<tr><td colspan="10" style="color:var(--muted);">No open equity positions (100% Cash / Settled).</td></tr>';
  }

  function renderSvgCandlesFallback(container, candles, overlays) {
    var recent = candles.slice(-110);
    if (!recent.length) {
      container.innerHTML = '<div style="padding:20px;color:var(--muted);">No candle data.</div>';
      return;
    }
    var w = container.clientWidth || 900;
    var h = container.clientHeight || 450;
    var minP = Infinity;
    var maxP = -Infinity;
    recent.forEach(function (c) {
      minP = Math.min(minP, c.low);
      maxP = Math.max(maxP, c.high);
    });
    overlays.forEach(function (o) {
      if (o.price) {
        minP = Math.min(minP, o.price * 0.99);
        maxP = Math.max(maxP, o.price * 1.01);
      }
    });
    var pad = 28;
    var span = Math.max(1, maxP - minP);
    function yOf(p) { return h - pad - ((p - minP) / span) * (h - 2 * pad); }
    var bw = (w - 80) / recent.length;

    var parts = ['<svg width="100%" height="100%" viewBox="0 0 ' + w + " " + h + '">'];
    overlays.forEach(function (o) {
      if (!o.price) return;
      var y = yOf(o.price);
      parts.push('<line x1="20" y1="' + y + '" x2="' + (w - 60) + '" y2="' + y + '" stroke="' + o.color + '" stroke-width="1.5" stroke-dasharray="5,4" />');
      parts.push('<text x="' + (w - 58) + '" y="' + (y + 4) + '" fill="' + o.color + '" font-size="10.5" font-family="monospace">' + o.label + "</text>");
    });
    recent.forEach(function (c, i) {
      var x = 22 + i * bw;
      var col = c.close >= c.open ? "#10b981" : "#fb7185";
      var yTop = yOf(Math.max(c.open, c.close));
      var yBot = yOf(Math.min(c.open, c.close));
      parts.push('<line x1="' + (x + bw * 0.35) + '" y1="' + yOf(c.high) + '" x2="' + (x + bw * 0.35) + '" y2="' + yOf(c.low) + '" stroke="' + col + '" stroke-width="1"/>');
      parts.push('<rect x="' + x + '" y="' + yTop + '" width="' + Math.max(2, bw * 0.7) + '" height="' + Math.max(1.5, yBot - yTop) + '" fill="' + col + '"/>');
    });
    parts.push("</svg>");
    container.innerHTML = parts.join("");
  }

  function renderTradingViewChart(symbol, ticketOverride) {
    var container = document.getElementById("tv-chart-container");
    var candles = ((state.candlesData || {}).candles || {})[symbol] || [];
    var tvLink = document.getElementById("tv-external-link");
    tvLink.href = symbol === "VNINDEX"
      ? "https://www.tradingview.com/chart/?symbol=HOSE%3AVNINDEX"
      : "https://www.tradingview.com/chart/?symbol=HOSE%3A" + encodeURIComponent(symbol);

    var ticket = ticketOverride || ((state.signalsData || {}).v7_tickets || []).find(function (t) { return t.symbol === symbol; });
    var lastC = candles[candles.length - 1] || {};
    var overlays = [];
    if (ticket) {
      overlays.push({ price: ticket.entry_low, color: "#38bdf8", label: "Entry Low " + fmtVnd(ticket.entry_low) });
      overlays.push({ price: ticket.entry_high, color: "#38bdf8", label: "Entry High " + fmtVnd(ticket.entry_high) });
      overlays.push({ price: ticket.tp1_price, color: "#10b981", label: "TP1 50% " + fmtVnd(ticket.tp1_price) });
      overlays.push({ price: ticket.tp2_price, color: "#34d399", label: "TP2 100% " + fmtVnd(ticket.tp2_price) });
      overlays.push({ price: ticket.stop_loss_price, color: "#fb7185", label: "Hard SL " + fmtVnd(ticket.stop_loss_price) });
      document.getElementById("chart-bracket-summary").textContent =
        symbol + " | Entry [" + fmtVnd(ticket.entry_low) + "-" + fmtVnd(ticket.entry_high) + "] | TP2 " + fmtVnd(ticket.tp2_price) + " | SL " + fmtVnd(ticket.stop_loss_price);
      document.getElementById("chart-caption").textContent = ticket.veteran_rationale_vi || "";
    } else {
      if (lastC.ceiling) overlays.push({ price: lastC.ceiling, color: "#a855f7", label: "HOSE +7% " + fmtVnd(lastC.ceiling) });
      if (lastC.floor) overlays.push({ price: lastC.floor, color: "#f59e0b", label: "HOSE -7% " + fmtVnd(lastC.floor) });
      document.getElementById("chart-bracket-summary").textContent = symbol + " Close: " + fmtVnd(lastC.close || 0) + " VND";
      document.getElementById("chart-caption").textContent = "Showing empirical daily candles + HOSE +/-7% price limits.";
    }

    if (typeof window.LightweightCharts === "undefined") {
      renderSvgCandlesFallback(container, candles, overlays);
      return;
    }

    container.innerHTML = "";
    var chart = window.LightweightCharts.createChart(container, {
      width: container.clientWidth || 900,
      height: 455,
      layout: { background: { color: "#080d1a" }, textColor: "#cbd5e1" },
      grid: { vertLines: { color: "rgba(148,163,184,0.08)" }, horzLines: { color: "rgba(148,163,184,0.08)" } },
      timeScale: { borderColor: "rgba(148,163,184,0.2)" }
    });
    var cSeries = chart.addCandlestickSeries({
      upColor: "#10b981", downColor: "#fb7185", borderVisible: false, wickUpColor: "#10b981", wickDownColor: "#fb7185"
    });
    var viewCandles = candles.slice(-260);
    cSeries.setData(viewCandles.map(function (c) {
      return { time: c.time, open: c.open, high: c.high, low: c.low, close: c.close };
    }));
    var vSeries = chart.addHistogramSeries({
      color: "rgba(56,189,248,0.32)", priceFormat: { type: "volume" }, priceScaleId: ""
    });
    vSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });
    vSeries.setData(viewCandles.map(function (c) {
      return { time: c.time, value: c.volume, color: c.close >= c.open ? "rgba(16,185,129,0.35)" : "rgba(251,113,133,0.35)" };
    }));
    overlays.forEach(function (o) {
      if (o.price) {
        cSeries.createPriceLine({ price: o.price, color: o.color, lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: o.label });
      }
    });
    chart.timeScale().fitContent();
  }

  function renderArenaScreen() {
    var arena = state.arenaData || {};
    var tbody = document.querySelector("#arena-leaderboard-table tbody");
    tbody.innerHTML = (arena.leaderboard || []).map(function (r) {
      var cls = r.total_return_pct >= 0 ? "pos" : "neg";
      var ev = r.event_counts || {};
      var badge = r.bot_name === "MAVE-Q_v7" ? ' class="pill pill-emerald"' : "";
      return (
        "<tr>" +
        '<td class="mono">' + r.rank + "</td>" +
        "<td><span" + badge + ">" + r.bot_name + "</span></td>" +
        '<td class="mono">' + fmtVnd(r.nav_vnd) + "</td>" +
        '<td class="mono ' + cls + '">' + (r.total_return_pct >= 0 ? "+" : "") + r.total_return_pct + "%</td>" +
        '<td class="mono">' + r.net_sharpe + "</td>" +
        '<td class="mono neg">' + r.max_drawdown_pct + "%</td>" +
        '<td class="mono">' + r.win_rate_pct + "%</td>" +
        '<td class="mono">' + r.trades_closed + "</td>" +
        '<td class="mono">' + (ev.CANCELLED_FOMO_GAP || 0) + "</td>" +
        '<td class="mono">' + (ev.LOCKED_T25 || 0) + "</td>" +
        "</tr>"
      );
    }).join("");

    var regCard = document.getElementById("benchmark-regimes-card");
    var regimes = arena.benchmark_regimes || {};
    var regKeys = Object.keys(regimes);
    if (regKeys.length) {
      regCard.style.display = "block";
      var tHead = document.querySelector("#benchmark-regimes-table thead");
      var tBody = document.querySelector("#benchmark-regimes-table tbody");
      tHead.innerHTML = "<tr><th>Regime</th><th>Strategy / Bot</th><th>Return %</th><th>Sharpe</th><th>MaxDD %</th><th>Final NAV</th></tr>";
      var rows = [];
      regKeys.forEach(function (rk) {
        var rObj = regimes[rk] || {};
        (rObj.leaderboard || []).slice(0, 6).forEach(function (item) {
          rows.push(
            "<tr><td>" + rk + "</td><td><strong>" + item.bot_name + '</strong></td><td class="mono">' +
            item.total_return_pct + '%</td><td class="mono">' + item.net_sharpe + '</td><td class="mono">' +
            item.max_drawdown_pct + '%</td><td class="mono">' + fmtVnd(item.nav_vnd) + "</td></tr>"
          );
        });
      });
      tBody.innerHTML = rows.join("");
    }

    var trBody = document.querySelector("#recent-trades-table tbody");
    trBody.innerHTML = (arena.recent_trades_v7 || []).slice(0, 35).map(function (t) {
      var cls = Number(t.pnl_vnd) >= 0 ? "pos" : "neg";
      return (
        "<tr><td class='mono'>" + t.date + "</td><td><strong>" + t.symbol + "</strong></td><td>" + t.side +
        "</td><td>" + t.reason + "</td><td class='mono'>" + fmtVnd(t.shares) + "</td><td class='mono'>" +
        fmtVnd(t.price) + "</td><td class='mono'>" + fmtVnd(t.fee_vnd) + "</td><td class='mono " + cls + "'>" +
        fmtVnd(t.pnl_vnd) + "</td></tr>"
      );
    }).join("");
  }

  function renderArenaEquityChart() {
    var container = document.getElementById("arena-equity-chart");
    var curves = (state.arenaData || {}).equity_curves || {};
    var names = Object.keys(curves);
    if (!names.length || !curves[names[0]].length) {
      container.innerHTML = '<div style="padding:20px;color:var(--muted);">No equity curve history yet.</div>';
      return;
    }
    var palette = ["#10b981", "#38bdf8", "#f59e0b", "#fb7185", "#a78bfa", "#34d399", "#60a5fa", "#f472b6", "#facc15", "#94a3b8"];
    var w = container.clientWidth || 900;
    var h = 300;
    var minV = Infinity;
    var maxV = -Infinity;
    names.forEach(function (nm) {
      curves[nm].forEach(function (pt) {
        minV = Math.min(minV, pt.nav_vnd);
        maxV = Math.max(maxV, pt.nav_vnd);
      });
    });
    var span = Math.max(1e6, maxV - minV);
    var parts = ['<svg width="100%" height="100%" viewBox="0 0 ' + w + " " + h + '">'];
    names.forEach(function (nm, bi) {
      var pts = curves[nm];
      if (!pts || pts.length < 2) return;
      var dStr = pts.map(function (pt, i) {
        var x = 20 + (i / (pts.length - 1)) * (w - 170);
        var y = h - 22 - ((pt.nav_vnd - minV) / span) * (h - 44);
        return (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
      }).join(" ");
      var strokeW = nm === "MAVE-Q_v7" ? "2.6" : "1.2";
      var col = palette[bi % palette.length];
      parts.push('<path d="' + dStr + '" fill="none" stroke="' + col + '" stroke-width="' + strokeW + '" opacity="' + (nm === "MAVE-Q_v7" ? "1" : "0.75") + '"/>');
      parts.push('<text x="' + (w - 142) + '" y="' + (22 + bi * 22) + '" fill="' + col + '" font-size="11" font-family="monospace">' + nm.slice(0, 18) + "</text>");
    });
    parts.push("</svg>");
    container.innerHTML = parts.join("");
  }

  function runInBrowserBacktest() {
    if (!window.V7BracketBacktester || !state.candlesData) return;
    var sym = document.getElementById("bt-symbol").value;
    var candles = (state.candlesData.candles || {})[sym] || [];
    var params = {
      startDate: document.getElementById("bt-start").value.trim(),
      endDate: document.getElementById("bt-end").value.trim(),
      entryLowPct: Number(document.getElementById("bt-elow").value) / 100.0,
      entryHighPct: Number(document.getElementById("bt-ehigh").value) / 100.0,
      tp1Pct: Number(document.getElementById("bt-tp1").value) / 100.0,
      tp2Pct: Number(document.getElementById("bt-tp2").value) / 100.0,
      slPct: Number(document.getElementById("bt-sl").value) / 100.0,
      enforceT25: document.getElementById("bt-t25").checked
    };
    var res = window.V7BracketBacktester.runBacktest(sym, candles, params);
    var ev = res.eventCounts || {};
    var kpis = [
      { label: "Final NAV", val: fmtVnd(res.finalNavVnd) + " ₫", sub: "Compute time: " + res.elapsedMs + " ms" },
      { label: "Total Return", val: res.totalReturnPct + "%", sub: "Sharpe: " + res.netSharpe },
      { label: "Max Drawdown", val: res.maxDrawdownPct + "%", sub: "Win Rate: " + res.winRatePct + "%" },
      { label: "TP1/TP2 vs SL", val: (ev.TP1_PARTIAL || 0) + "+" + (ev.TP2_FULL || 0) + " / " + ((ev.SL_HARD || 0) + (ev.SL_GAP_DOWN || 0)), sub: "FOMO Skip: " + (ev.CANCELLED_FOMO_GAP || 0) + " | T+2.5 Lock: " + (ev.LOCKED_T25 || 0) }
    ];
    document.getElementById("bt-kpis").innerHTML = kpis.map(function (k) {
      return '<div class="glass-card"><div class="kpi-label">' + k.label + '</div><div class="kpi-val">' + k.val + '</div><div class="kpi-sub">' + k.sub + "</div></div>";
    }).join("");

    var eqBox = document.getElementById("bt-equity-chart");
    var eq = res.equityCurve || [];
    if (eq.length >= 2) {
      var w = eqBox.clientWidth || 760;
      var h = 280;
      var minV = Math.min.apply(null, eq.map(function (p) { return p.navVnd; }));
      var maxV = Math.max.apply(null, eq.map(function (p) { return p.navVnd; }));
      var span = Math.max(1e6, maxV - minV);
      var path = eq.map(function (p, idx) {
        var x = 18 + (idx / (eq.length - 1)) * (w - 36);
        var y = h - 20 - ((p.navVnd - minV) / span) * (h - 40);
        return (idx === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
      }).join(" ");
      eqBox.innerHTML = '<svg width="100%" height="100%" viewBox="0 0 ' + w + " " + h + '"><path d="' + path + '" fill="none" stroke="#10b981" stroke-width="2.2"/></svg>';
    } else {
      eqBox.innerHTML = '<div style="padding:20px;color:var(--muted);">No data points.</div>';
    }

    document.querySelector("#bt-trades-table tbody").innerHTML = (res.tradeLog || []).slice().reverse().slice(0, 60).map(function (tr) {
      var cls = tr.pnlVnd >= 0 ? "pos" : "neg";
      return "<tr><td class='mono'>" + tr.date + "</td><td>" + tr.side + "</td><td>" + tr.reason + "</td><td class='mono'>" + fmtVnd(tr.shares) + "</td><td class='mono'>" + fmtVnd(tr.price) + "</td><td class='mono " + cls + "'>" + fmtVnd(tr.pnlVnd) + "</td><td class='mono'>" + (tr.pnlPct * 100).toFixed(2) + "%</td></tr>";
    }).join("");
  }

  function renderEvolutionScreen() {
    var ev = state.evolutionData || {};
    var logsEl = document.getElementById("weekly-logs-list");
    var wlogs = ev.weekly_logs || [];
    logsEl.innerHTML = wlogs.length ? wlogs.map(function (w) {
      var pillCls = w.promoted ? "pill-emerald" : "pill-coral";
      var pm = w.post_mortem || {};
      return (
        '<div class="glass-card">' +
        '<div class="ticket-head"><strong>' + w.date + '</strong><span class="pill ' + pillCls + '">' + w.gate_status + "</span></div>" +
        '<div class="ticket-note">' + (w.digest_vi || "") + "</div>" +
        '<div class="kpi-sub mono" style="margin-top:8px;">PBO=' + w.candidate_pbo + " | GlobalPBO=" + w.global_pbo + " | OOS SR=" + w.candidate_oos_sharpe + " | TP=" + (pm.tp_hits || 0) + " SL=" + (pm.sl_hits || 0) + "</div>" +
        "</div>"
      );
    }).join("") : '<div class="ticket-note">No weekend consolidation logs yet.</div>';

    var nas = ev.latest_nas || {};
    document.getElementById("nas-pbo-pill").textContent = nas.global_pbo !== undefined
      ? ("Global PBO = " + Number(nas.global_pbo).toFixed(4) + " | Accepted " + nas.n_accepted + "/" + nas.n_topologies_evaluated)
      : "No NAS report yet";
    var nBody = document.querySelector("#nas-table tbody");
    nBody.innerHTML = (nas.records || []).map(function (r) {
      var m = r.metrics || {};
      var badge = r.accepted ? "pill-emerald" : "pill-coral";
      return (
        "<tr><td class='mono'>" + r.rank + "</td><td><strong>" + r.genome.genome_id + "</strong></td><td>" + r.stage +
        "</td><td class='mono'>" + m.median_cpcv_oos_sharpe + "</td><td class='mono'>" + m.mean_cpcv_oos_ic +
        "</td><td class='mono'>" + m.pbo_assigned + "</td><td class='mono'>" + (Number(m.haircut_ratio || 0) * 100).toFixed(1) + "%" +
        "</td><td class='mono'>" + m.shock_1p5x_sharpe + "</td><td class='mono'>" + m.nas_objective +
        '</td><td><span class="pill ' + badge + '">' + (r.accepted ? "PASS" : (m.failed_gates || ["REJECT"]).join(",")) + "</span></td></tr>"
      );
    }).join("");
  }

  async function loadAllData() {
    var results = await Promise.all([
      fetchJsonSafe("./data/meta.json"),
      fetchJsonSafe("./data/market_candles.json"),
      fetchJsonSafe("./data/accounts_arena.json"),
      fetchJsonSafe("./data/signals_tickets.json"),
      fetchJsonSafe("./data/weekly_evolution.json")
    ]);
    state.meta = results[0];
    state.candlesData = results[1];
    state.arenaData = results[2];
    state.signalsData = results[3];
    state.evolutionData = results[4];

    document.getElementById("data-provenance-tag").textContent =
      (state.meta.is_synthetic ? "Synthetic" : "REAL VN MARKET") + " | " +
      state.meta.symbols_count + " tickers | " + state.meta.date_min + " -> " + state.meta.date_max;

    var syms = (state.candlesData.symbols || ["FPT"]);
    ["chart-symbol-select", "bt-symbol"].forEach(function (selId) {
      var sel = document.getElementById(selId);
      sel.innerHTML = syms.map(function (s) { return '<option value="' + s + '">' + s + "</option>"; }).join("");
      if (syms.indexOf("FPT") >= 0) sel.value = "FPT";
    });
    state.activeSymbol = document.getElementById("chart-symbol-select").value;

    renderSignalsScreen();
    renderArenaScreen();
    renderEvolutionScreen();
    runInBrowserBacktest();
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".tab-btn").forEach(function (btn) {
      btn.addEventListener("click", function () { switchTab(btn.getAttribute("data-tab")); });
    });
    document.getElementById("btn-lang-toggle").addEventListener("click", function () {
      state.lang = state.lang === "vi" ? "en" : "vi";
      applyI18n();
    });
    document.getElementById("chart-symbol-select").addEventListener("change", function (e) {
      state.activeSymbol = e.target.value;
      state.activeTicket = null;
      renderTradingViewChart(state.activeSymbol, null);
    });
    document.querySelectorAll(".bt-preset").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.getElementById("bt-start").value = btn.getAttribute("data-start");
        document.getElementById("bt-end").value = btn.getAttribute("data-end");
        runInBrowserBacktest();
      });
    });
    [["bt-elow", "bt-elow-val"], ["bt-ehigh", "bt-ehigh-val"], ["bt-tp1", "bt-tp1-val"], ["bt-tp2", "bt-tp2-val"], ["bt-sl", "bt-sl-val"]].forEach(function (pair) {
      document.getElementById(pair[0]).addEventListener("input", function (e) {
        document.getElementById(pair[1]).textContent = e.target.value + "%";
        runInBrowserBacktest();
      });
    });
    document.getElementById("btn-run-backtest").addEventListener("click", runInBrowserBacktest);

    ["btn-run-daily", "btn-run-weekend"].forEach(function (btnId) {
      document.getElementById(btnId).addEventListener("click", async function () {
        var btn = document.getElementById(btnId);
        btn.disabled = true;
        try {
          var endpoint = btnId === "btn-run-daily" ? "./api/run-daily" : "./api/run-weekend";
          await fetch(endpoint, { method: "POST" });
          await loadAllData();
        } finally {
          btn.disabled = false;
        }
      });
    });

    [["btn-auth-register", "./api/auth/register"], ["btn-auth-login", "./api/auth/login"]].forEach(function (pair) {
      document.getElementById(pair[0]).addEventListener("click", async function () {
        if (!state.serverOnline) {
          document.getElementById("auth-msg").textContent = "Backend server required for Auth/Billing (static GitHub Pages preview only).";
          return;
        }
        var email = document.getElementById("auth-email").value;
        var name = document.getElementById("auth-name").value;
        var password = document.getElementById("auth-pass").value;
        var r = await fetch(pair[1], {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email: email, password: password, full_name: name })
        });
        var j = await r.json();
        if (j.ok && j.token) {
          state.authToken = j.token;
          state.currentUser = j.user;
          localStorage.setItem("mqv7_token", j.token);
          document.getElementById("auth-msg").textContent = "Success: logged in as " + j.user.email;
          await loadBillingScreen();
        } else {
          document.getElementById("auth-msg").textContent = "Error: " + (j.error || "failed");
        }
      });
    });

    document.getElementById("btn-auth-logout").addEventListener("click", function () {
      state.authToken = "";
      state.currentUser = null;
      localStorage.removeItem("mqv7_token");
      loadBillingScreen();
    });

    document.getElementById("btn-sandbox-confirm").addEventListener("click", async function () {
      if (!state.latestOrder || !state.authToken) return;
      var r = await fetch("./api/billing/sandbox-confirm", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: "Bearer " + state.authToken },
        body: JSON.stringify({ order_code: state.latestOrder.order_code })
      });
      var j = await r.json();
      if (j.ok && j.order) {
        document.getElementById("billing-order-info").textContent =
          "Order: " + j.order.order_code + " | Status: " + j.order.status + " | Tx: " + (j.order.tx_ref || "");
        await loadBillingScreen();
      }
    });

    applyI18n();
    detectServerMode();
    loadAllData().catch(function (err) {
      document.getElementById("data-provenance-tag").textContent = "Data load note: " + err.message;
    });
  });
})();
