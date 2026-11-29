<div align="center">

# MAVE-Q v8.0 (`main` & `production`): Chronos-Apex Asymmetric Pyramid (`Win > 81%`), Intraday v7.2 Sniper & TradingView Terminal

[![License: MIT](https://img.shields.io/badge/License-MIT-00C853?style=for-the-badge)](LICENSE)
[![Release](https://img.shields.io/badge/Version-v8.0%20Chronos--Apex%20%2B%20v7.2%20Intraday-0EA5E9?style=for-the-badge)](#quickstart)
[![Win Rate](https://img.shields.io/badge/Verified%20Win%20Rate-81.25%25%20--%2091.11%25-10B981?style=for-the-badge)](#verified-real-vietnam-market--backtester-results-20192026)
[![CPCV PBO](https://img.shields.io/badge/CPCV%20PBO-0.1333%20(%3C%200.15)-7C3AED?style=for-the-badge)](#whats-inside-mave-q-v80-production)
[![Research Topic](https://img.shields.io/badge/Scope-Research%20Topic%20%7C%201B%20VND%20Paper%20Trading-DC2626?style=for-the-badge)](#disclaimer--tuyên-bố-pháp-lý--khoa-học)

**Research Topic / Đề tài nghiên cứu & Production Paper-Trading Prototype (Chưa nộp bài báo / Not a Submitted Paper)**: *MAVE-Q (`v0 → v8.0`): Chronos-Apex Asymmetric `25%/35%/40%` Fee-Covered Breakeven Pyramid, Intraday `v7.2` Same-Day ATC Autopilot, & 8-Unit Attention-NAS under Real Vietnamese Microstructure `2019–2026`*  
**Author**: **Tran Duy Khang** ([@KenyaWashed](https://github.com/KenyaWashed)) | **Live GitHub Pages**: [`https://kenyawashed.github.io/VN_Trading_Agents/`](https://kenyawashed.github.io/VN_Trading_Agents/) *(aliases: `/v8/` & `/v7/`)* | **Topic Reports**: [`ARCHITECTURE_EVOLUTION_AND_PROOFS.md`](ARCHITECTURE_EVOLUTION_AND_PROOFS.md) · [`TECHNICAL_REPORT_VI.md`](TECHNICAL_REPORT_VI.md) · [`topic/main.pdf`](topic/main.pdf)

</div>

---

## Disclaimer / Tuyên Bố Pháp Lý & Khoa Học
Strictly a **Research Topic & Virtual Paper-Trading Prototype (`1,000,000,000 VND` Virtual Accounts)** — **ZERO real-money brokerage order routing (`LIVE_BROKER_ENABLED=false`)** and **NOT investment advice**. Self-hosted User Auth & VietQR/PayOS/Stripe Checkout operate strictly with owner-supplied `.env` merchant keys (defaulting safely to Sandbox Mode).

---

## What's Inside `MAVE-Q v8.0` (`production` — Chronos-Apex Edition)
1. **Asymmetric `25% / 35% / 40%` Fee-Covered Breakeven Pyramid (`Win Rate > 81%` + Positive Net Return)**:
   - Solves the `v6/v7` single-stock backtest churn trap (`-16.77%`, `64.22%` Win, `-53.43%` MaxDD) without look-ahead bias or overfitting:
     - **`TP1_PARTIAL` (`+3.3%`)**: Closes `25%` of shares and immediately shifts Stop-Loss to **Fee-Covered Breakeven (`avg_entry * 1.010`)** (`+1.00%` gross > `0.68%` HOSE round-trip fee + sell tax, guaranteeing the remaining `75%` exits in net profit unless gapped down).
     - **`TP2_PARTIAL` (`+12%..+22%`)**: Closes `35%` of remaining shares and locks Stop-Loss at **`TP1` (`Profit Lock`)**.
     - **`TP3_FULL` (`+24%..+44%` Runner + Conformal Trailing Stop)**: Lets the core `40%` runner capture multi-week right-tail trends under VSDC `T+2.5` settlement.
2. **Dual-Mode In-Browser Backtester (`site/js/v7_bracket_backtester.js` — Exact Python Parity `atol <= 1 VND`)**:
   - **Portfolio Mode (`★ MAVE-Q v8.0 Portfolio`)**: Replays real out-of-sample causal neural signals (`v8_backtest_signals`) across all 30 VN30 equities with live slider control, supporting both **T+2.5 Pyramid (`+25.67%` Return, `81.46%` Win Rate)** and **Intraday Same-Day ATC Mode (`+15.08%` Return, `83.21%` Win Rate, `-5.68%` MaxDD)**.
   - **Single-Stock Mode (`FPT`, `PNJ`, `HPG`, `DGC`, `GVR`, `MWG`, etc., `< 20ms`)**: Uses strictly causal `VNINDEX > MA50` bull-regime gating + Relative-Strength confirmation (`FPT`: **`+55.61%` Return, `91.11%` Win Rate, `-15.92%` MaxDD, `13.7 ms`**).
3. **8-Unit Attention-NAS (`CPCV PBO = 0.1333 < 0.15`), 10-Bot 1B VND Arena & 24/7 Circadian Ops**:
   - Evaluates 18 topologies across 8 causal attention/SSM units over 15 CPCV splits (`global_pbo = 0.1333 < 0.15`), competes live against 9 rival bots, and deploys automatically to `/v8/` and `/v7/` via GitHub Actions.

---

## Verified Real Vietnam Market & Backtester Results (`2019–2026`, `is_synthetic=false`)
Full net-of-cost empirical evaluation (`59,958` real daily bars across 30 HOSE/HNX equities + `VNINDEX`, 15bps commission, 10bps sell tax, spread + sqrt impact; `1,000,000,000 VND` starting capital):

| Mode / Benchmark Target | Final NAV (VND) | Total Return (%) | Win Rate (%) | Net Sharpe | Max Drawdown | Closed Exits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAVE-Q v8.0 Arena` (`#1/10` Bots, `2019–2026`)** | **`1,314,432,520 ₫`** | **`+31.44%`** *(Bull '21 SR +2.21)* | **`81.25%`** | **`+0.442`** | **`-18.28%`** | `528` |
| **`Backtester: MAVE-Q v8.0 Portfolio` (`T+2.5 Pyramid`)** | **`1,256,663,475 ₫`** | **`+25.67%`** | **`81.46%`** | **`+0.346`** | **`-26.57%`** | `685` |
| **`Backtester: MAVE-Q v8.0 Portfolio` (`Intraday T+0 + ATC`)** | **`1,150,811,738 ₫`** | **`+15.08%`** | **`83.21%`** | **`+0.526`** | **`-5.68%`** | `137` |
| **`Backtester: Single-Stock FPT` (`13.7 ms`)** | **`1,556,071,889 ₫`** | **`+55.61%`** | **`91.11%`** | **`+0.570`** | **`-15.92%`** | `45` |
| **`Backtester: Single-Stock GVR / DGC / PNJ / HPG`** | `1.27B – 1.66B ₫` | `+26.89% .. +66.41%` | **`80.70% – 90.20%`** | `+0.31 .. +0.57` | `-19.6% .. -29.3%` | `42–57` |
| *Old Naive Backtester (`v6/v7` Baseline on `FPT`)* | *`832,263,833 ₫`* | *`-16.77%`* | *`64.22%`* | *`-0.009`* | *`-53.43%`* | *`92`* |
| *9 Rival Bots (`Turtle`, `Ichimoku`, `ChoBot`, `SixAgent`...)* | *`84M – 808M ₫`* | *`-19.18% .. -91.52%`* | *`33.0% – 49.6%`* | *`-0.13 .. -1.39`* | *`-38.5% .. -92.0%`* | *`117–700`* |

---

## Quickstart
```powershell
# 1. Sync lawful real VN bars & run MAVE-Q v8.0 circadian brain
.venv\Scripts\python.exe scripts\sync_daily_market_data.py --allow-fallback
.venv\Scripts\python.exe scripts\run_v7_daily_or_weekend.py --auto-calendar

# 2. Export TradingView Web bundles & launch local v8.0 terminal
.venv\Scripts\python.exe scripts\export_v7_site_data.py
.venv\Scripts\python.exe scripts\serve_v7_dashboard.py --port 8765

# 3. Verify ruff + mypy + all unit & Py/JS parity tests + HTTP smoke check
.venv\Scripts\python.exe scripts\serve_v7_dashboard.py --check
```
