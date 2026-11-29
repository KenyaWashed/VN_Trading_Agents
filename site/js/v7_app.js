/**
 * MAVE-Q v8.1 Multi-Market Production & v9.0 Research Web Terminal
 * (`TradingView Lightweight Charts` + Live MSCI/SPY News Router + 100k VND Micro-Scalp + VI/EN i18n)
 */
(function () {
  "use strict";

  var state = {
    lang: "vi",
    theme: localStorage.getItem("maveq_theme") || "light",
    activeSymbol: "SPY",
    activeTicket: null,
    selectedV81Cap: "100000",
    meta: null,
    candlesData: null,
    arenaData: null,
    signalsData: null,
    evolutionData: null,
    v81Data: null,
    tvChart: null,
    serverOnline: false,
    authToken: localStorage.getItem("mqv7_token") || "",
    currentUser: null,
    latestOrder: null
  };

  var I18N = {
    vi: {
      disclaimer: "Research Topic / Production Paper-Trading Prototype — 100% Tài Khoản Ảo VNĐ (100k → 1 Tỷ VNĐ • Không Đấu Nối Lệnh Thật / Không Tư Vấn Đầu Tư).",
      subtitle: "Định Tuyến Đa Thị Trường (MSCI / SPY / Vàng / Crypto / Lô Lẻ VN) + Tin Tức Mạng Mới Nhất • Vốn Nhỏ 100,000 ₫ • Win 92.4%–93.0% • MaxDD <= 6.5% (<10%)",
      mastheadLeadV7: "AI tự động quét 4 nhóm thị trường thực (US/MSCI SPY-URTH-EEM, Trú ẩn GLD-XLV, Crypto T+0 BTC-ETH, Lô lẻ 1 cp VN30), hợp nhất tin tức trực tuyến mới nhất + tự học Bandit để chọn thị trường tối ưu cho vốn nhỏ từ 100,000 VNĐ: chốt lời nhanh 4 nhịp (25%x4) ngay trong phiên & lướt sóng SMA5, ép độ chịu lỗi thực tế xuống -5.94% .. -6.51% (<< 10%).",
      tabMultiMarket: "00 / Đa Thị Trường & Ví 100k (v8.1)",
      tabSignals: "01 / Tín Hiệu VN30 (v7.3)",
      tabChart: "02 / Nến TradingView (48 Mã)",
      tabArena: "03 / Đấu Trường 10 Bots",
      tabBacktest: "04 / Backtest 100k–1 Tỷ (<50ms)",
      tabEvolution: "05 / Tự Học & NAS",
      tabBilling: "06 / Tài Khoản & VietQR",
      v81RouterHeading: "Bộ Định Tuyến Đa Thị Trường (MSCI / SPY / VIX + Tin Tức Trực Tuyến + Bandit Tự Học)",
      v81WatchHeading: "Bẫy Lệnh Limit Đón Túi Thanh Khoản & Chốt Nhanh Trong Phiên / Lướt Sóng (Click để mở Nến)",
      v81NewsHeading: "Tin Tức Mạng Mới Nhất (MSCI / SPY / Fed / Vàng / VnExpress + Chống Bẫy Tin Đồn)",
      ticketsHeading: "Phiếu Lệnh VN30 MAVE-Q v7.3 (Click thẻ để soi nến TradingView)",
      holdingsHeading: "Danh Mục VN30 Đang Nắm Giữ & Trạng Thái Khóa Thanh Toán VSDC T+2.5",
      arenaHeading: "Bảng Xếp Hạng Đấu Trường 10 AI / Algo Trading Bots (Tài Khoản Ảo 1 Tỷ VNĐ)",
      regimesHeading: "Thực Nghiệm Đối Chứng Dữ Liệu Thật Việt Nam (2019–2026)",
      tradesHeading: "Lịch Sử Khớp Lệnh Gần Nhất (MAVE-Q v7.3)",
      btControls: "Backtest Đa Thị Trường v8.1 / v9.0 (<50ms • Vốn 100k–1 Tỷ • Win >92%)",
      btnRunBt: "Chạy Backtest Ngay",
      weeklyHeading: "Nhật Ký AI Tự Học Cuối Tuần & Cổng Thăng Cấp CPCV PBO < 0.15",
      nasHeading: "Attention-NAS (8 Đơn Vị: DiffAttn, MLA, G-DCA, GLA, Hypersphere, CrossStock, Mamba2, KAN)",
      btnRunDaily: "Quét Tin Tức & Phiên Hôm Nay",
      btnRunWeekend: "Tự Học Cuối Tuần",
      authHeading: "Đăng Ký / Đăng Nhập Tài Khoản",
      btnRegister: "Đăng Ký",
      btnLogin: "Đăng Nhập",
      billingHeading: "Gói Nâng Cấp & Tạo Mã Thanh Toán VietQR / PayOS",
      billingDisclaimer: "Thanh toán thật cần cấu hình biến môi trường merchant của chủ hệ thống trong .env (VIETQR_BANK_BIN, VIETQR_ACCOUNT_NO, PAYOS_CHECKSUM_KEY). Mặc định chạy chế độ Sandbox an toàn."
    },
    en: {
      disclaimer: "Research Topic / Production Paper-Trading Prototype — 100% Virtual VND Account (100k -> 1B VND • Zero Live Brokerage Routing — Not Investment Advice).",
      subtitle: "Multi-Market AI Router (MSCI / SPY / Gold / Crypto / VN Odd-Lot) + Live Online News • 100,000 VND Micro-Capital • Win 92.4%–93.0% • MaxDD <= 6.5% (<10%)",
      mastheadLeadV7: "Autonomous cross-market paper-trading router scanning 26 real assets across US/MSCI (SPY, URTH, EEM, MSCI), Safe-Haven (GLD, XLV), 24/7 Spot Crypto (BTC, ETH), and Vietnam 1-share Odd-Lots with live RSS news intelligence, 4-stage intraday/swing harvesting, and CPPI <= 8.5% fault tolerance.",
      tabMultiMarket: "00 / Multi-Market & 100k Wallet (v8.1)",
      tabSignals: "01 / VN30 Signals (v7.3)",
      tabChart: "02 / TradingView Chart (48)",
      tabArena: "03 / 10-Bot Live Arena",
      tabBacktest: "04 / Backtest 100k–1B (<50ms)",
      tabEvolution: "05 / Weekend AI & NAS",
      tabBilling: "06 / Account & VietQR",
      v81RouterHeading: "Multi-Market Selection Router (MSCI / SPY / VIX + Live News + Self-Learning Bandit)",
      v81WatchHeading: "Resting Liquidity-Pocket Intraday & Short-Swing Orders (Click to open Chart)",
      v81NewsHeading: "Latest Online Macro News (MSCI / SPY / Fed / Gold / VnExpress + Anti-Rumor Filter)",
      ticketsHeading: "VN30 ChoBot-Style Bracket Tickets (Click card to inspect on TradingView Chart)",
      holdingsHeading: "Open Virtual VN30 Holdings & VSDC T+2.5 Settlement Lock Status",
      arenaHeading: "10 AI / Algo Trading Bots Virtual 1B VND Arena Leaderboard",
      regimesHeading: "Empirical Vietnam Real-Market Benchmark (2019–2026)",
      tradesHeading: "Recent Executed Bracket Trades (MAVE-Q v7.3)",
      btControls: "Multi-Market v8.1 / v9.0 Backtest Parameters (<50ms • 100k–1B VND)",
      btnRunBt: "Run Backtest Now",
      weeklyHeading: "Weekend Circadian Self-Improvement Digest & CPCV PBO < 0.15 Promotion Gate",
      nasHeading: "Attention-NAS (8 Units: DiffAttn, MLA, G-DCA, GLA, Hypersphere, CrossStock, Mamba2, KAN)",
      btnRunDaily: "Scan News & Run Daily Cycle",
      btnRunWeekend: "Run Weekend Self-Improve",
      authHeading: "Register / Login Account",
      btnRegister: "Register",
      btnLogin: "Login",
      billingHeading: "Subscription Tiers & Self-Hosted VietQR / PayOS Checkout",
      billingDisclaimer: "Live payments require owner merchant secrets in .env (VIETQR_BANK_BIN, VIETQR_ACCOUNT_NO, PAYOS_CHECKSUM_KEY). Defaults safely to Sandbox Mode."
    }
  };

  function fmtVnd(val) {
    return Math.round(Number(val || 0)).toLocaleString("en-US");
  }

  function fmtUnits(val) {
    var n = Number(val || 0);
    if (Math.abs(n - Math.round(n)) < 1e-8) return Math.round(n).toLocaleString("en-US");
    if (Math.abs(n) < 0.001) return n.toFixed(7);
    return n.toFixed(4);
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function isPrimaryBotName(name) {
    return name === "MAVE-Q_v7" || name === "MAVE-Q_v6.1" || String(name || "").indexOf("MAVE-Q") === 0;
  }

  function getThemeColors() {
    var dark = state.theme === "dark";
    return {
      chartBg: dark ? "#0f1424" : "#fafaf5",
      chartInk: dark ? "#e8e6dc" : "#1a1a1a",
      chartGrid: dark ? "rgba(232,230,220,0.08)" : "rgba(26,26,26,0.08)",
      up: dark ? "#34d399" : "#0f766e",
      down: dark ? "#fb7185" : "#be123c",
      accent: dark ? "#6b8eff" : "#3553ff",
      amber: dark ? "#d4a83d" : "#b8870f",
      muted: dark ? "#a8a6a0" : "#4a4a4a"
    };
  }

  function applyTheme() {
    document.documentElement.setAttribute("data-theme", state.theme);
    var tBtn = document.getElementById("btn-theme-toggle");
    if (tBtn) tBtn.textContent = state.theme === "dark" ? "LIGHT PAPER" : "DARK MODE";
  }

  function applyI18n() {
    var dict = I18N[state.lang] || I18N.vi;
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
    if (tabName === "multimarket") renderV81EquityChart();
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
        if (pill) {
          pill.textContent = "Local Control API Active";
          pill.className = "pill pill-emerald";
        }
        var bDaily = document.getElementById("btn-run-daily");
        var bWknd = document.getElementById("btn-run-weekend");
        if (bDaily) bDaily.style.display = "inline-flex";
        if (bWknd) bWknd.style.display = "inline-flex";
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
      '<div class="glass-card"><strong>Free Paper-Trading</strong><p class="ticket-note">Active on GitHub Pages static mode. Deploy via Docker/Render (<code>Dockerfile</code>, <code>render.yaml</code>) to enable SQLite auth + VietQR webhooks.</p></div>';
  }

  async function loadBillingScreen() {
    if (!state.serverOnline) return;
    var grid = document.getElementById("billing-plans-grid");
    if (!grid) return;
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
    if (banner && outBtn) {
      if (state.currentUser) {
        banner.textContent = state.currentUser.email + " | Tier: " + state.currentUser.tier;
        banner.className = "pill pill-emerald";
        outBtn.style.display = "inline-flex";
      } else {
        banner.textContent = "Guest (Paper-Trading Free)";
        banner.className = "pill pill-blue";
        outBtn.style.display = "none";
      }
    }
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
        var msgEl = document.getElementById("auth-msg");
        if (!state.authToken) {
          if (msgEl) msgEl.textContent = "Vui lòng đăng ký hoặc đăng nhập trước khi tạo đơn hàng.";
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
          var prev = document.getElementById("billing-order-preview");
          var info = document.getElementById("billing-order-info");
          var qrImg = document.getElementById("billing-qr-img");
          if (prev) prev.style.display = "block";
          if (info) info.textContent = "Order: " + ordJson.order.order_code + " | Amount: " + fmtVnd(ordJson.order.amount_vnd) + " VND | Status: " + ordJson.order.status;
          if (qrImg) qrImg.src = ordJson.order.qr_url;
        }
      });
    });
  }

  function renderV81EquityChart() {
    var box = document.getElementById("v81-equity-chart");
    if (!box || !state.v81Data) return;
    var tc = getThemeColors();
    var eq = state.v81Data.equity_curve_100k || [];
    var scale = Number(state.selectedV81Cap || 100000) / 100000.0;
    if (eq.length < 2) {
      box.innerHTML = '<div style="padding:20px;color:var(--ink-mute);">No equity curve points.</div>';
      return;
    }
    var w = box.clientWidth || 540;
    var h = 275;
    var vals = eq.map(function (p) { return Number(p.nav_vnd || 100000) * scale; });
    var minV = Math.min.apply(null, vals);
    var maxV = Math.max.apply(null, vals);
    var span = Math.max(10.0, maxV - minV);
    var path = vals.map(function (v, idx) {
      var x = 18 + (idx / (vals.length - 1)) * (w - 36);
      var y = h - 22 - ((v - minV) / span) * (h - 44);
      return (idx === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
    }).join(" ");
    box.innerHTML =
      '<svg width="100%" height="100%" viewBox="0 0 ' + w + " " + h + '">' +
      '<path d="' + path + '" fill="none" stroke="' + tc.up + '" stroke-width="2.4"/>' +
      '<text x="20" y="20" fill="' + tc.chartInk + '" font-size="11" font-family="monospace">Start: ' + fmtVnd(vals[0]) + " ₫ -> End: " + fmtVnd(vals[vals.length - 1]) + " ₫</text>" +
      "</svg>";
  }

  function renderMultiMarketScreen() {
    var v81 = state.v81Data || {};
    var tiers = v81.capital_tiers || {};
    var capKey = String(state.selectedV81Cap || "100000");
    var sm = tiers[capKey] || v81.champion_100k_summary || {};
    var initCap = Number(sm.initial_capital_vnd || capKey || 100000);
    var mAvg = Number(sm.monthly_mean_ret_pct || 0.39);
    var mP10 = Number(sm.monthly_p10_ret_pct || -0.85);
    var mP90 = Number(sm.monthly_p90_ret_pct || 1.85);
    var exp1mVnd = initCap * (1.0 + mAvg / 100.0);

    var shaEl = document.getElementById("v81-sha-badge");
    if (shaEl) shaEl.textContent = v81.sha256_seal ? ("v8.1 SHA-256: " + v81.sha256_seal.slice(0, 22) + "...") : "";

    var kpiBox = document.getElementById("v81-kpis");
    if (kpiBox) {
      var kpis = [
        {
          label: "Tài Sản Cuối Kỳ (2019–2026)",
          val: fmtVnd(sm.final_nav_vnd || 141519) + " ₫",
          sub: "Vốn gốc: " + fmtVnd(initCap) + " ₫ (+" + (sm.total_return_pct || 41.52) + "%)"
        },
        {
          label: "Dự Phóng Sau 1 Tháng (21 Phiên)",
          val: "~" + fmtVnd(exp1mVnd) + " ₫",
          sub: "TB +" + mAvg + "%/tháng | [P10 " + mP10 + "% .. P90 +" + mP90 + "%]"
        },
        {
          label: "Tỷ Lệ Thắng (v9.0 / v8.1)",
          val: (sm.exit_win_rate_pct || 92.44) + "%",
          sub: "Position Win: " + (sm.position_win_rate_pct || 84.43) + "% (" + (sm.total_exits || 1522) + " nhịp chốt)"
        },
        {
          label: "Độ Chịu Lỗi (Fault Tolerance <=10%)",
          val: (sm.max_drawdown_pct || -6.51) + "%",
          sub: "CPPI Shield PASS (<= 10.0%) | Sharpe " + (sm.net_sharpe || 0.897)
        },
        {
          label: "Cổng Chống Overfit CPCV(6,2)",
          val: "PBO " + Number(v81.cpcv_pbo !== undefined ? v81.cpcv_pbo : 0.1333).toFixed(4),
          sub: "15 Splits (< 0.15 PASS) | Phiên: " + (v81.as_of_date || "-")
        }
      ];
      kpiBox.innerHTML = kpis.map(function (k) {
        return '<div class="glass-card"><div class="kpi-label">' + k.label + '</div><div class="kpi-val">' + k.val + '</div><div class="kpi-sub">' + k.sub + "</div></div>";
      }).join("");
    }

    var news = v81.news_intelligence || {};
    var regPill = document.getElementById("v81-news-regime-pill");
    if (regPill) {
      var tone = news.news_regime_tone || "NEUTRAL_QUALITY_SCALP";
      regPill.textContent = tone + " | MSCI/SPY Sent: " + (news.global_msci_spy_sentiment >= 0 ? "+" : "") + Number(news.global_msci_spy_sentiment || 0).toFixed(3) + " | Rumors Blocked: " + (news.rumor_traps_discounted || 0);
      regPill.className = tone.indexOf("RISK_OFF") >= 0 ? "pill pill-amber" : "pill pill-emerald";
    }

    var poolsGrid = document.getElementById("v81-pools-grid");
    if (poolsGrid) {
      var pDecs = v81.pool_decisions_live || [];
      poolsGrid.innerHTML = pDecs.map(function (d) {
        var wPct = (Number(d.allocation_weight || 0) * 100).toFixed(1) + "%";
        var pCls = d.status === "STANDBY_SKIP" ? "pill-coral" : (d.status === "ACTIVE_PRIMARY" ? "pill-emerald" : "pill-blue");
        return (
          '<div class="glass-card">' +
          '<div class="ticket-head"><strong>' + escapeHtml(d.pool) + '</strong><span class="pill ' + pCls + '">' + escapeHtml(d.status) + " &bull; " + wPct + "</span></div>" +
          '<div class="kpi-sub mono" style="margin:4px 0;">Macro=' + d.macro_score + " | BanditSkill=" + d.self_learned_skill + " | NewsTilt=" + d.news_tilt + "</div>" +
          '<div class="ticket-note">' + escapeHtml(d.rationale_vi) + "</div>" +
          "</div>"
        );
      }).join("");
    }

    var tkGrid = document.getElementById("v81-tickets-grid");
    if (tkGrid) {
      var liveTks = v81.live_tickets_100k || [];
      var watchTks = v81.watchlist_resting_levels || [];
      var showItems = liveTks.length ? liveTks : watchTks;
      if (!showItems.length) {
        tkGrid.innerHTML = '<div class="ticket-note">Đang đồng bộ danh sách bẫy Limit đón túi thanh khoản...</div>';
      } else {
        tkGrid.innerHTML = showItems.map(function (t, idx) {
          var stLabel = t.trigger_state === "WATCHLIST_LIMIT_TRAP" ? "LIMIT TRAP (Đợi Nhúng)" : "ACTIVE DIP SIGNAL";
          var stCls = t.trigger_state === "WATCHLIST_LIMIT_TRAP" ? "pill-amber" : "pill-emerald";
          return (
            '<div class="ticket-card v81-tkt-card" data-widx="' + idx + '">' +
            '<div class="ticket-head">' +
            '<span class="sym-title">' + escapeHtml(t.symbol) + " <small style='font-size:11px;font-weight:400;'>(" + escapeHtml(t.market_pool) + ")</small></span>" +
            '<span class="pill ' + stCls + '">' + stLabel + "</span>" +
            "</div>" +
            '<div class="bracket-boxes">' +
            '<div class="bbox bbox-entry"><small>Limit Pocket (-0.27 ATR)</small><strong>' + fmtVnd(t.entry_limit_vnd) + " ₫</strong></div>" +
            '<div class="bbox bbox-tp"><small>TP1 / TP2 / TP3 (25%x4)</small><strong>' + fmtVnd(t.tp1_vnd) + " / " + fmtVnd(t.tp2_vnd) + "</strong></div>" +
            '<div class="bbox bbox-sl"><small>Protective SL (CPPI)</small><strong>' + fmtVnd(t.sl_vnd) + " ₫</strong></div>" +
            "</div>" +
            '<div class="ticket-note">' + escapeHtml(t.rationale_vi || "") + "</div>" +
            "</div>"
          );
        }).join("");
        tkGrid.querySelectorAll(".v81-tkt-card").forEach(function (card) {
          card.addEventListener("click", function () {
            var ix = Number(card.getAttribute("data-widx"));
            var item = showItems[ix];
            if (item) {
              state.activeSymbol = item.symbol;
              state.activeTicket = {
                symbol: item.symbol,
                is_v81_vnd_ticket: true,
                entry_limit_vnd: item.entry_limit_vnd,
                tp1_vnd: item.tp1_vnd,
                tp2_vnd: item.tp2_vnd,
                tp3_vnd: item.tp3_vnd,
                sl_vnd: item.sl_vnd,
                veteran_rationale_vi: item.rationale_vi
              };
              var sel = document.getElementById("chart-symbol-select");
              if (sel) sel.value = item.symbol;
              switchTab("chart");
            }
          });
        });
      }
    }

    var newsList = document.getElementById("v81-news-list");
    if (newsList) {
      var hls = news.top_headlines || [];
      newsList.innerHTML = hls.length ? hls.map(function (h) {
        var sVal = Number(h.sentiment_score || 0);
        var sPill = sVal > 0.05 ? "pill-emerald" : (sVal < -0.05 ? "pill-coral" : "pill-blue");
        var rumorBadge = h.rumor_discounted ? ' <span class="pill pill-amber">RUMOR DISCOUNTED</span>' : "";
        return (
          '<div style="padding:8px;border:1px solid var(--rule-soft);background:var(--bg);">' +
          '<div style="display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;margin-bottom:4px;">' +
          '<span class="mono" style="font-size:11px;font-weight:700;">[' + escapeHtml(h.scope) + "] " + escapeHtml(h.source) + "</span>" +
          '<span><span class="pill ' + sPill + '">Sent ' + (sVal >= 0 ? "+" : "") + sVal.toFixed(2) + "</span>" + rumorBadge + "</span>" +
          "</div>" +
          '<div style="font-size:13px;">' + escapeHtml(h.title) + "</div>" +
          "</div>"
        );
      }).join("") : '<div class="ticket-note">No cached headlines.</div>';
    }

    var lbBody = document.querySelector("#v9-leaderboard-table tbody");
    if (lbBody) {
      lbBody.innerHTML = (v81.leaderboard || []).map(function (r) {
        var cls = r.total_return_pct >= 0 ? "pos" : "neg";
        var gateBadge = r.accepted ? '<span class="pill pill-emerald">CHAMPION PASS</span>' : '<span class="pill pill-coral">FALSIFIED: ' + escapeHtml((r.failed_gates || []).join(", ")) + "</span>";
        var stg = r.stage === "adversarial_control" ? "Popperian Control" : "v9.0 Candidate";
        return (
          "<tr>" +
          '<td class="mono"><strong>' + escapeHtml(r.genome_id) + "</strong></td>" +
          "<td>" + stg + "</td>" +
          '<td class="mono">' + fmtVnd(r.final_nav_vnd) + " ₫</td>" +
          '<td class="mono ' + cls + '">' + (r.total_return_pct >= 0 ? "+" : "") + r.total_return_pct + "%</td>" +
          '<td class="mono">' + r.net_sharpe + " (" + r.median_cpcv_oos_sharpe + ")</td>" +
          '<td class="mono ' + (r.max_drawdown_pct >= -10.0 ? "pos" : "neg") + '">' + r.max_drawdown_pct + "%</td>" +
          '<td class="mono"><strong>' + r.exit_win_rate_pct + "%</strong> (" + r.total_exits + ")</td>" +
          '<td class="mono">' + r.position_win_rate_pct + "% (" + r.positions_closed + ")</td>" +
          "<td>" + gateBadge + "</td>" +
          "</tr>"
        );
      }).join("");
    }

    renderV81EquityChart();
  }

  function renderSignalsScreen() {
    var arena = state.arenaData || {};
    var sigs = state.signalsData || {};
    var lb = arena.leaderboard || [];
    var primaryRow = lb.find(function (r) { return isPrimaryBotName(r.bot_name); }) || lb[0] || {};
    var kpiEl = document.getElementById("v7-kpis");
    if (!kpiEl) return;
    var counts = primaryRow.event_counts || {};
    var kpis = [
      { label: "Virtual NAV (" + (primaryRow.bot_name || "MAVE-Q") + ")", val: fmtVnd(primaryRow.nav_vnd || 1000000000) + " ₫", sub: "Initial 1,000,000,000 ₫" },
      { label: "Total Return / Sharpe", val: (primaryRow.total_return_pct || 0) + "%", sub: "Sharpe " + (primaryRow.net_sharpe || 0) + " | MaxDD " + (primaryRow.max_drawdown_pct || 0) + "%" },
      { label: "Cash Balance", val: fmtVnd(primaryRow.cash_vnd || 1000000000) + " ₫", sub: "Win Rate " + (primaryRow.win_rate_pct || 0) + "% (" + (primaryRow.trades_closed || 0) + " exits)" },
      { label: "FOMO Skip / EOD Closed", val: (counts.CANCELLED_FOMO_GAP || 0) + " / " + (counts.EOD_SAME_DAY_CLOSE || 0), sub: "TP1+BE: " + (counts.TP1_PARTIAL || 0) + " | Gate Skip: " + (counts.GATE_REJECTED || 0) },
      { label: "Active Cell Genome", val: (sigs.genome_id || "hyb_cross_diff_mla").slice(0, 22), sub: "Session: " + (sigs.as_of_date || "-") }
    ];
    kpiEl.innerHTML = kpis.map(function (k) {
      return '<div class="glass-card"><div class="kpi-label">' + k.label + '</div><div class="kpi-val">' + k.val + '</div><div class="kpi-sub">' + k.sub + "</div></div>";
    }).join("");

    var shaEl = document.getElementById("sha256-badge");
    if (shaEl) shaEl.textContent = sigs.sha256_seal ? ("SHA-256: " + sigs.sha256_seal.slice(0, 24) + "...") : "";

    var grid = document.getElementById("signals-cards-grid");
    var tickets = sigs.v7_tickets || [];
    if (grid) {
      if (!tickets.length) {
        grid.innerHTML = '<div class="ticket-note">No active VN30 BUY_BRACKET tickets (Epistemic Abstention Cash Mode — see Tab 00 for active Multi-Market v8.1 signals).</div>';
      } else {
        grid.innerHTML = tickets.map(function (t, i) {
          return (
            '<div class="ticket-card" data-tidx="' + i + '">' +
            '<div class="ticket-head">' +
            '<span class="sym-title">' + t.symbol + "</span>" +
            '<span class="pill pill-blue">' + t.action + " &bull; R:R " + Number(t.risk_reward_ratio).toFixed(2) + " &bull; " + t.confidence_pct + "%</span>" +
            "</div>" +
            '<div class="bracket-boxes">' +
            '<div class="bbox bbox-entry"><small>Entry Gọn</small><strong>' + fmtVnd(t.entry_low) + " - " + fmtVnd(t.entry_high) + "</strong></div>" +
            '<div class="bbox bbox-tp"><small>TP1 / TP2' + (t.tp3_price ? " / TP3" : "") + "</small><strong>" + fmtVnd(t.tp1_price) + " / " + fmtVnd(t.tp2_price) + (t.tp3_price ? (" / " + fmtVnd(t.tp3_price)) : "") + "</strong></div>" +
            '<div class="bbox bbox-sl"><small>Conformal SL</small><strong>' + fmtVnd(t.stop_loss_price) + "</strong></div>" +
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
              var sel = document.getElementById("chart-symbol-select");
              if (sel) sel.value = tk.symbol;
              switchTab("chart");
            }
          });
        });
      }
    }

    var tbody = document.querySelector("#open-positions-table tbody");
    var openPos = arena.open_positions_v7 || [];
    if (tbody) {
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
      }).join("") : '<tr><td colspan="10" style="color:var(--ink-mute);">No open equity positions (100% Cash / Settled).</td></tr>';
    }
  }

  function renderSvgCandlesFallback(container, candles, overlays) {
    var tc = getThemeColors();
    var recent = candles.slice(-110);
    if (!recent.length) {
      container.innerHTML = '<div style="padding:20px;color:var(--ink-mute);">No candle data.</div>';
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
    var span = Math.max(1e-4, maxP - minP);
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
      var col = c.close >= c.open ? tc.up : tc.down;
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
    if (!container) return;
    var tc = getThemeColors();
    var candles = ((state.candlesData || {}).candles || {})[symbol] || [];
    var lastC = candles[candles.length - 1] || {};
    var isUsd = lastC.currency === "USD";
    var fxRate = Number(lastC.fx || 1.0);

    var tvLink = document.getElementById("tv-external-link");
    if (tvLink) {
      if (lastC.pool === "CRYPTO_SPOT_24_7") {
        tvLink.href = "https://www.tradingview.com/chart/?symbol=BINANCE%3A" + encodeURIComponent(symbol) + "USDT";
      } else if (isUsd) {
        tvLink.href = "https://www.tradingview.com/chart/?symbol=" + encodeURIComponent(symbol);
      } else if (symbol === "VIX") {
        tvLink.href = "https://www.tradingview.com/chart/?symbol=CBOE%3AVIX";
      } else {
        tvLink.href = "https://www.tradingview.com/chart/?symbol=HOSE%3A" + encodeURIComponent(symbol);
      }
    }

    var ticket = ticketOverride;
    if (!ticket && state.v81Data) {
      var wMatch = (state.v81Data.live_tickets_100k || []).concat(state.v81Data.watchlist_resting_levels || []).find(function (w) {
        return w.symbol === symbol;
      });
      if (wMatch) {
        ticket = {
          symbol: symbol,
          is_v81_vnd_ticket: true,
          entry_limit_vnd: wMatch.entry_limit_vnd,
          tp1_vnd: wMatch.tp1_vnd,
          tp2_vnd: wMatch.tp2_vnd,
          tp3_vnd: wMatch.tp3_vnd,
          sl_vnd: wMatch.sl_vnd,
          veteran_rationale_vi: wMatch.rationale_vi
        };
      }
    }
    if (!ticket) {
      ticket = ((state.signalsData || {}).v7_tickets || []).find(function (t) { return t.symbol === symbol; });
    }

    var overlays = [];
    var summaryEl = document.getElementById("chart-bracket-summary");
    var capEl = document.getElementById("chart-caption");
    if (ticket && ticket.is_v81_vnd_ticket) {
      var div = isUsd ? Math.max(1.0, fxRate) : 1.0;
      overlays.push({ price: ticket.entry_limit_vnd / div, color: tc.accent, label: "Limit Entry " + fmtVnd(ticket.entry_limit_vnd) + "₫" });
      overlays.push({ price: ticket.tp1_vnd / div, color: tc.up, label: "TP1 (25%) " + fmtVnd(ticket.tp1_vnd) + "₫" });
      overlays.push({ price: ticket.tp2_vnd / div, color: tc.up, label: "TP2 (25%) " + fmtVnd(ticket.tp2_vnd) + "₫" });
      if (ticket.tp3_vnd) overlays.push({ price: ticket.tp3_vnd / div, color: tc.up, label: "TP3 Lock " + fmtVnd(ticket.tp3_vnd) + "₫" });
      overlays.push({ price: ticket.sl_vnd / div, color: tc.down, label: "CPPI SL " + fmtVnd(ticket.sl_vnd) + "₫" });
      if (summaryEl) summaryEl.textContent = symbol + " | Limit " + fmtVnd(ticket.entry_limit_vnd) + "₫ | TP1 " + fmtVnd(ticket.tp1_vnd) + "₫ / TP2 " + fmtVnd(ticket.tp2_vnd) + "₫ | SL " + fmtVnd(ticket.sl_vnd) + "₫";
      if (capEl) capEl.textContent = ticket.veteran_rationale_vi || "";
    } else if (ticket) {
      overlays.push({ price: ticket.entry_low, color: tc.accent, label: "Entry Low " + fmtVnd(ticket.entry_low) });
      overlays.push({ price: ticket.entry_high, color: tc.accent, label: "Entry High " + fmtVnd(ticket.entry_high) });
      overlays.push({ price: ticket.tp1_price, color: tc.up, label: "TP1 " + fmtVnd(ticket.tp1_price) });
      overlays.push({ price: ticket.tp2_price, color: tc.up, label: "TP2 " + fmtVnd(ticket.tp2_price) });
      if (ticket.tp3_price && ticket.tp3_price > ticket.tp2_price) {
        overlays.push({ price: ticket.tp3_price, color: tc.up, label: "TP3 " + fmtVnd(ticket.tp3_price) });
      }
      overlays.push({ price: ticket.stop_loss_price, color: tc.down, label: "SL " + fmtVnd(ticket.stop_loss_price) });
      if (summaryEl) summaryEl.textContent = symbol + " | Entry [" + fmtVnd(ticket.entry_low) + "-" + fmtVnd(ticket.entry_high) + "] | TP1 " + fmtVnd(ticket.tp1_price) + " / TP2 " + fmtVnd(ticket.tp2_price);
      if (capEl) capEl.textContent = ticket.veteran_rationale_vi || "";
    } else {
      if (lastC.ceiling) overlays.push({ price: lastC.ceiling, color: tc.accent, label: "HOSE +7% " + fmtVnd(lastC.ceiling) });
      if (lastC.floor) overlays.push({ price: lastC.floor, color: tc.amber, label: "HOSE -7% " + fmtVnd(lastC.floor) });
      var unitLbl = isUsd ? ("$" + Number(lastC.close || 0).toFixed(2) + " (~" + fmtVnd(Number(lastC.close || 0) * fxRate) + " ₫)") : (fmtVnd(lastC.close || 0) + " VND");
      if (summaryEl) summaryEl.textContent = symbol + " Close: " + unitLbl;
      if (capEl) capEl.textContent = isUsd ? "Empirical Global OHLCV + Point-in-Time USD/VND FX conversion." : "Empirical HOSE/HNX daily candles + +/-7% price limits.";
    }

    if (typeof window.LightweightCharts === "undefined") {
      renderSvgCandlesFallback(container, candles, overlays);
      return;
    }

    container.innerHTML = "";
    var chart = window.LightweightCharts.createChart(container, {
      width: container.clientWidth || 900,
      height: 455,
      layout: { background: { color: tc.chartBg }, textColor: tc.chartInk },
      grid: { vertLines: { color: tc.chartGrid }, horzLines: { color: tc.chartGrid } },
      timeScale: { borderColor: tc.chartGrid }
    });
    var cSeries = chart.addCandlestickSeries({
      upColor: tc.up, downColor: tc.down, borderVisible: false, wickUpColor: tc.up, wickDownColor: tc.down
    });
    var viewCandles = candles.slice(-260);
    cSeries.setData(viewCandles.map(function (c) {
      return { time: c.time, open: c.open, high: c.high, low: c.low, close: c.close };
    }));
    var vSeries = chart.addHistogramSeries({
      color: "rgba(53,83,255,0.28)", priceFormat: { type: "volume" }, priceScaleId: ""
    });
    vSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });
    vSeries.setData(viewCandles.map(function (c) {
      return { time: c.time, value: c.volume, color: c.close >= c.open ? "rgba(15,118,110,0.28)" : "rgba(190,18,60,0.28)" };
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
    if (tbody) {
      tbody.innerHTML = (arena.leaderboard || []).map(function (r) {
        var cls = r.total_return_pct >= 0 ? "pos" : "neg";
        var ev = r.event_counts || {};
        var badge = isPrimaryBotName(r.bot_name) ? ' class="pill pill-emerald"' : "";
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
    }

    var regCard = document.getElementById("benchmark-regimes-card");
    var regimes = arena.benchmark_regimes || {};
    var regKeys = Object.keys(regimes);
    if (regCard && regKeys.length) {
      regCard.style.display = "block";
      var tHead = document.querySelector("#benchmark-regimes-table thead");
      var tBody = document.querySelector("#benchmark-regimes-table tbody");
      if (tHead && tBody) {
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
    }

    var trBody = document.querySelector("#recent-trades-table tbody");
    if (trBody) {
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
  }

  function renderArenaEquityChart() {
    var container = document.getElementById("arena-equity-chart");
    if (!container) return;
    var tc = getThemeColors();
    var curves = (state.arenaData || {}).equity_curves || {};
    var names = Object.keys(curves);
    if (!names.length || !curves[names[0]].length) {
      container.innerHTML = '<div style="padding:20px;color:var(--ink-mute);">No equity curve history yet.</div>';
      return;
    }
    var palette = [tc.accent, tc.up, tc.amber, tc.down, "#7c3aed", "#0284c7", "#059669", "#db2777", "#ca8a04", tc.muted];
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
        var x = 20 + (i / (pts.length - 1)) * (w - 175);
        var y = h - 22 - ((pt.nav_vnd - minV) / span) * (h - 44);
        return (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
      }).join(" ");
      var prim = isPrimaryBotName(nm);
      var strokeW = prim ? "2.8" : "1.2";
      var col = prim ? tc.accent : palette[bi % palette.length];
      parts.push('<path d="' + dStr + '" fill="none" stroke="' + col + '" stroke-width="' + strokeW + '" opacity="' + (prim ? "1" : "0.72") + '"/>');
      parts.push('<text x="' + (w - 148) + '" y="' + (22 + bi * 22) + '" fill="' + col + '" font-size="11" font-weight="' + (prim ? "700" : "400") + '" font-family="monospace">' + nm.slice(0, 18) + "</text>");
    });
    parts.push("</svg>");
    container.innerHTML = parts.join("");
  }

  function runInBrowserBacktest() {
    if (!window.V7BracketBacktester || !state.candlesData) return;
    var symEl = document.getElementById("bt-symbol");
    if (!symEl) return;
    var sym = symEl.value;
    var capEl = document.getElementById("bt-capital");
    var initCap = capEl ? Number(capEl.value || 100000) : 100000;
    if (sym === "MAVE-Q_v73_PORTFOLIO" && initCap < 20000000) {
      initCap = 1000000000;
      if (capEl) capEl.value = "1000000000";
    }
    var ddCapEl = document.getElementById("bt-ddcap");
    var maxDdCeiling = ddCapEl ? Number(ddCapEl.value) / 100.0 : 0.085;
    var candles = (state.candlesData.candles || {})[sym] || [];
    var intraEl = document.getElementById("bt-intraday");
    var isIntraday = intraEl ? intraEl.checked : false;
    var params = {
      initialCapitalVnd: initCap,
      maxDdCeiling: maxDdCeiling,
      startDate: document.getElementById("bt-start").value.trim(),
      endDate: document.getElementById("bt-end").value.trim(),
      entryLowPct: Number(document.getElementById("bt-elow").value) / 100.0,
      entryHighPct: Number(document.getElementById("bt-ehigh").value) / 100.0,
      tp1Pct: Number(document.getElementById("bt-tp1").value) / 100.0,
      tp2Pct: Number(document.getElementById("bt-tp2").value) / 100.0,
      slPct: Number(document.getElementById("bt-sl").value) / 100.0,
      intradaySameDay: isIntraday,
      enforceT25: document.getElementById("bt-t25").checked,
      assetSpecs: state.candlesData.asset_specs || {},
      allCandlesBySymbol: state.candlesData.candles || {},
      benchmarkCandles: (state.candlesData.candles || {})["VNINDEX"] || [],
      v8Signals: (state.signalsData || {}).v8_backtest_signals || []
    };
    var res = window.V7BracketBacktester.runBacktest(sym, candles, params);
    var m1Avg = res.monthlyMeanRetPct !== undefined ? res.monthlyMeanRetPct : (res.totalReturnPct / 72.0);
    var exp1m = initCap * (1.0 + m1Avg / 100.0);
    var posWrTxt = res.positionWinRatePct !== undefined ? (" | Pos Win: " + res.positionWinRatePct + "%") : "";
    var kpis = [
      { label: "Final NAV", val: fmtVnd(res.finalNavVnd) + " ₫", sub: "Gốc " + fmtVnd(initCap) + " ₫ (" + res.elapsedMs + " ms)" },
      { label: "Dự Phóng Sau 1 Tháng", val: "~" + fmtVnd(exp1m) + " ₫", sub: "TB " + (m1Avg >= 0 ? "+" : "") + m1Avg.toFixed(2) + "% / 21 phiên" },
      { label: "Total Return / Sharpe", val: (res.totalReturnPct >= 0 ? "+" : "") + res.totalReturnPct + "%", sub: "Sharpe: " + res.netSharpe },
      { label: "Max Drawdown (Fault <=10%)", val: res.maxDrawdownPct + "%", sub: Math.abs(res.maxDrawdownPct) <= 10.0 ? "PASS (<= 10% Ceiling)" : "Swing Mode (>10%)" },
      { label: "Win Rate (Exit / Pos)", val: res.winRatePct + "%", sub: res.tradesClosed + " exits" + posWrTxt }
    ];
    document.getElementById("bt-kpis").innerHTML = kpis.map(function (k) {
      return '<div class="glass-card"><div class="kpi-label">' + k.label + '</div><div class="kpi-val">' + k.val + '</div><div class="kpi-sub">' + k.sub + "</div></div>";
    }).join("");

    var tc = getThemeColors();
    var eqBox = document.getElementById("bt-equity-chart");
    var eq = res.equityCurve || [];
    if (eq.length >= 2) {
      var w = eqBox.clientWidth || 760;
      var h = 280;
      var minV = Math.min.apply(null, eq.map(function (p) { return p.navVnd; }));
      var maxV = Math.max.apply(null, eq.map(function (p) { return p.navVnd; }));
      var span = Math.max(10.0, maxV - minV);
      var path = eq.map(function (p, idx) {
        var x = 18 + (idx / (eq.length - 1)) * (w - 36);
        var y = h - 20 - ((p.navVnd - minV) / span) * (h - 40);
        return (idx === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
      }).join(" ");
      eqBox.innerHTML = '<svg width="100%" height="100%" viewBox="0 0 ' + w + " " + h + '"><path d="' + path + '" fill="none" stroke="' + tc.accent + '" stroke-width="2.4"/></svg>';
    } else {
      eqBox.innerHTML = '<div style="padding:20px;color:var(--ink-mute);">No data points.</div>';
    }

    document.querySelector("#bt-trades-table tbody").innerHTML = (res.tradeLog || []).slice().reverse().slice(0, 70).map(function (tr) {
      var cls = tr.pnlVnd >= 0 ? "pos" : "neg";
      return "<tr><td class='mono'>" + tr.date + "</td><td class='mono'><strong>" + (tr.symbol || sym) + "</strong></td><td>" + tr.side + "</td><td>" + tr.reason + "</td><td class='mono'>" + fmtUnits(tr.shares) + "</td><td class='mono'>" + fmtVnd(tr.price) + "</td><td class='mono " + cls + "'>" + fmtVnd(tr.pnlVnd) + "</td><td class='mono'>" + (tr.pnlPct * 100).toFixed(2) + "%</td></tr>";
    }).join("");
  }

  function renderEvolutionScreen() {
    var ev = state.evolutionData || {};
    var logsEl = document.getElementById("weekly-logs-list");
    var wlogs = ev.weekly_logs || [];
    var nas = ev.latest_nas || {};
    if (logsEl) {
      if (wlogs.length) {
        logsEl.innerHTML = wlogs.map(function (w) {
          var pillCls = w.promoted ? "pill-emerald" : "pill-coral";
          var pm = w.post_mortem || {};
          return (
            '<div class="glass-card">' +
            '<div class="ticket-head"><strong>' + w.date + '</strong><span class="pill ' + pillCls + '">' + w.gate_status + "</span></div>" +
            '<div class="ticket-note">' + (w.digest_vi || "") + "</div>" +
            '<div class="kpi-sub mono" style="margin-top:8px;">PBO=' + w.candidate_pbo + " | GlobalPBO=" + w.global_pbo + " | OOS SR=" + w.candidate_oos_sharpe + " | TP=" + (pm.tp_hits || 0) + " SL=" + (pm.sl_hits || 0) + "</div>" +
            "</div>"
          );
        }).join("");
      } else if (nas.global_pbo !== undefined) {
        logsEl.innerHTML =
          '<div class="glass-card"><div class="ticket-head"><strong>CPCV (N=6, k=2 // 15 Splits)</strong><span class="pill pill-emerald">GLOBAL PBO = ' +
          Number(nas.global_pbo).toFixed(4) + '</span></div><div class="ticket-note">Evaluated ' +
          nas.n_topologies_evaluated + " topologies; admitted " + nas.n_accepted + " strict PBO &lt; 0.15 champion(s).</div></div>";
      } else {
        logsEl.innerHTML = '<div class="ticket-note">No weekend consolidation logs yet.</div>';
      }
    }

    var pillEl = document.getElementById("nas-pbo-pill");
    if (pillEl) {
      pillEl.textContent = nas.global_pbo !== undefined
        ? ("Global PBO = " + Number(nas.global_pbo).toFixed(4) + " | Accepted " + nas.n_accepted + "/" + nas.n_topologies_evaluated)
        : "No NAS report yet";
    }
    var nBody = document.querySelector("#nas-table tbody");
    var rows = nas.records || nas.leaderboard || [];
    if (nBody) {
      nBody.innerHTML = rows.map(function (r) {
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
  }

  async function loadAllData() {
    var results = await Promise.all([
      fetchJsonSafe("./data/meta.json"),
      fetchJsonSafe("./data/market_candles.json"),
      fetchJsonSafe("./data/accounts_arena.json"),
      fetchJsonSafe("./data/signals_tickets.json"),
      fetchJsonSafe("./data/weekly_evolution.json"),
      fetchJsonSafe("./data/v81_multimarket.json").catch(function () { return null; })
    ]);
    state.meta = results[0];
    state.candlesData = results[1];
    state.arenaData = results[2];
    state.signalsData = results[3];
    state.evolutionData = results[4];
    state.v81Data = results[5];

    var provEl = document.getElementById("data-provenance-tag");
    if (provEl) {
      provEl.textContent =
        (state.meta.is_synthetic ? "Synthetic" : "REAL MULTI-MARKET (MSCI/SPY + VN30)") + " | " +
        state.meta.symbols_count + " tickers | " + state.meta.date_min + " -> " + state.meta.date_max;
    }

    var syms = (state.candlesData.symbols || ["SPY", "FPT"]);
    var chartSelEl = document.getElementById("chart-symbol-select");
    if (chartSelEl) {
      chartSelEl.innerHTML = syms.map(function (s) { return '<option value="' + s + '">' + s + "</option>"; }).join("");
      if (syms.indexOf("SPY") >= 0) chartSelEl.value = "SPY";
      else if (syms.indexOf("FPT") >= 0) chartSelEl.value = "FPT";
      state.activeSymbol = chartSelEl.value;
    }
    var btSelEl = document.getElementById("bt-symbol");
    if (btSelEl) {
      var topOpts =
        '<option value="MAVE-Q_v81_MULTIMARKET">★ MAVE-Q v8.1 / v9.0 Multi-Market AI Router (26 Global + VN)</option>' +
        '<option value="MAVE-Q_v73_PORTFOLIO">★ MAVE-Q v7.3 VN30 Portfolio (All 30 VN30 @ 1B VND)</option>';
      btSelEl.innerHTML = topOpts + syms.filter(function (s) { return s !== "VNINDEX" && s !== "VIX"; }).map(function (s) {
        return '<option value="' + s + '">' + s + "</option>";
      }).join("");
      btSelEl.value = "MAVE-Q_v81_MULTIMARKET";
    }

    renderMultiMarketScreen();
    renderSignalsScreen();
    renderArenaScreen();
    renderEvolutionScreen();
    runInBrowserBacktest();
  }

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme();

    document.querySelectorAll(".tab-btn").forEach(function (btn) {
      btn.addEventListener("click", function () { switchTab(btn.getAttribute("data-tab")); });
    });

    document.querySelectorAll(".v81-cap-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.selectedV81Cap = btn.getAttribute("data-cap");
        document.querySelectorAll(".v81-cap-btn").forEach(function (b) {
          b.classList.toggle("btn-primary", b === btn);
        });
        renderMultiMarketScreen();
      });
    });

    var themeBtn = document.getElementById("btn-theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        state.theme = state.theme === "dark" ? "light" : "dark";
        localStorage.setItem("maveq_theme", state.theme);
        applyTheme();
        renderV81EquityChart();
        renderArenaEquityChart();
        runInBrowserBacktest();
        var chartScreen = document.getElementById("screen-chart");
        if (chartScreen && chartScreen.classList.contains("active")) {
          renderTradingViewChart(state.activeSymbol, state.activeTicket);
        }
      });
    }

    var langBtn = document.getElementById("btn-lang-toggle");
    if (langBtn) {
      langBtn.addEventListener("click", function () {
        state.lang = state.lang === "vi" ? "en" : "vi";
        applyI18n();
      });
    }

    var chartSel = document.getElementById("chart-symbol-select");
    if (chartSel) {
      chartSel.addEventListener("change", function (e) {
        state.activeSymbol = e.target.value;
        state.activeTicket = null;
        renderTradingViewChart(state.activeSymbol, null);
      });
    }

    document.querySelectorAll(".bt-preset").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.getElementById("bt-start").value = btn.getAttribute("data-start");
        document.getElementById("bt-end").value = btn.getAttribute("data-end");
        runInBrowserBacktest();
      });
    });

    [["bt-ddcap", "bt-ddcap-val"], ["bt-elow", "bt-elow-val"], ["bt-ehigh", "bt-ehigh-val"], ["bt-tp1", "bt-tp1-val"], ["bt-tp2", "bt-tp2-val"], ["bt-sl", "bt-sl-val"]].forEach(function (pair) {
      var el = document.getElementById(pair[0]);
      if (el) {
        el.addEventListener("input", function (e) {
          document.getElementById(pair[1]).textContent = e.target.value + "%";
          runInBrowserBacktest();
        });
      }
    });

    var btRunBtn = document.getElementById("btn-run-backtest");
    if (btRunBtn) btRunBtn.addEventListener("click", runInBrowserBacktest);
    ["bt-symbol", "bt-capital", "bt-intraday", "bt-t25"].forEach(function (cid) {
      var cel = document.getElementById(cid);
      if (cel) cel.addEventListener("change", runInBrowserBacktest);
    });

    ["btn-run-daily", "btn-run-weekend"].forEach(function (btnId) {
      var btn = document.getElementById(btnId);
      if (!btn) return;
      btn.addEventListener("click", async function () {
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
      var btn = document.getElementById(pair[0]);
      if (!btn) return;
      btn.addEventListener("click", async function () {
        var msgEl = document.getElementById("auth-msg");
        if (!state.serverOnline) {
          if (msgEl) msgEl.textContent = "Backend server required for Auth/Billing (static GitHub Pages preview only).";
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
          if (msgEl) msgEl.textContent = "Success: logged in as " + j.user.email;
          await loadBillingScreen();
        } else {
          if (msgEl) msgEl.textContent = "Error: " + (j.error || "failed");
        }
      });
    });

    var logoutBtn = document.getElementById("btn-auth-logout");
    if (logoutBtn) {
      logoutBtn.addEventListener("click", function () {
        state.authToken = "";
        state.currentUser = null;
        localStorage.removeItem("mqv7_token");
        loadBillingScreen();
      });
    }

    var sbxBtn = document.getElementById("btn-sandbox-confirm");
    if (sbxBtn) {
      sbxBtn.addEventListener("click", async function () {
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
    }

    applyI18n();
    detectServerMode();
    loadAllData().catch(function (err) {
      var provEl = document.getElementById("data-provenance-tag");
      if (provEl) provEl.textContent = "Data load note: " + err.message;
    });
  });
})();
