<div align="center">

# MAVE-Q v7.3 (`production` & `main`): Apex-Conformal Two-Stage Cushion Pyramid (`Sharpe +0.85..+0.91`, `Win > 80%`) & Intraday v7.2 Sniper

[![License: MIT](https://img.shields.io/badge/License-MIT-00C853?style=for-the-badge)](LICENSE)
[![Release](https://img.shields.io/badge/Production-v7.3%20Apex--Conformal%20%2B%20v7.2%20Intraday-0EA5E9?style=for-the-badge)](#quickstart)
[![Win Rate](https://img.shields.io/badge/Verified%20Exit%20Win%20Rate-80.77%25%20--%2087.88%25-10B981?style=for-the-badge)](#verified-real-vietnam-market--backtester-results-20192026)
[![CPCV PBO](https://img.shields.io/badge/CPCV%20PBO-0.1333%20(%3C%200.15)-7C3AED?style=for-the-badge)](#whats-inside-mave-q-v73-production)
[![Research Topic](https://img.shields.io/badge/Scope-Research%20Topic%20%7C%201B%20VND%20Paper%20Trading-DC2626?style=for-the-badge)](#disclaimer--tuyên-bố-pháp-lý--khoa-học)

**Research Topic / Đề tài nghiên cứu & Production Paper-Trading Prototype (Chưa nộp bài báo / Not a Submitted Paper)**: *MAVE-Q (`v0 → v7.3`): Popperian Audit of `v8.0`, Two-Stage Conformal Cushion Pyramid (`20%/45%/35%`), Intraday `v7.2` Same-Day ATC Autopilot, & 8-Unit Attention-NAS under Real Vietnamese Microstructure `2019–2026`*  
**Author**: **Tran Duy Khang** ([@KenyaWashed](https://github.com/KenyaWashed)) | **Live GitHub Pages**: [`https://kenyawashed.github.io/VN_Trading_Agents/`](https://kenyawashed.github.io/VN_Trading_Agents/) *(aliases: `/v7.3/`, `/v7/` & `/v8/`)* | **Topic Reports**: [`ARCHITECTURE_EVOLUTION_AND_PROOFS.md`](ARCHITECTURE_EVOLUTION_AND_PROOFS.md) · [`TECHNICAL_REPORT_VI.md`](TECHNICAL_REPORT_VI.md) · [`topic/main.pdf`](topic/main.pdf)

</div>

---

## Disclaimer / Tuyên Bố Pháp Lý & Khoa Học
Strictly a **Research Topic & Virtual Paper-Trading Prototype (`1,000,000,000 VND` Virtual Accounts)** — **ZERO real-money brokerage order routing (`LIVE_BROKER_ENABLED=false`)** and **NOT investment advice**. Self-hosted User Auth & VietQR/PayOS/Stripe Checkout operate strictly with owner-supplied `.env` merchant keys (defaulting safely to Sandbox Mode).

---

## What's Inside `MAVE-Q v7.3` (`production` — Popperian-Verified Apex-Conformal Edition)
1. **Popperian Audit of `v8.0` -> Promotion to Production `v7.3` (`2.2×–3.7×` Higher Return & `2×` Higher Sharpe while keeping `Win > 80%`)**:
   - Post-mortem code & forensic ledger review of `v8.0` uncovered **three critical defects** and eliminated all three in `v7.3`:
     - **Fixed Same-Bar Premature Trailing-Stop Bug**: `v8.0` evaluated `bar.low <= trail_px` on the very same candle that first broke `TP1`, prematurely selling `75%` of breakout positions on morning dips. `v7.3` activates `Conformal Trailing` strictly on sessions *after* `TP2` is confirmed (`0` losing trailing stops).
     - **Two-Stage Conformal Cushion Pyramid (`20% / 45% / 35%`)**: `v8.0` locked `BE+Fee (+1.00%)` immediately at `+3.3%` (`< 1 ATR` cushion), choking multi-week compounders. `v7.3` harvests `20%` early at `TP1 (+3.5%)` while keeping the Conformal SL intact, then harvests `45%` at **Conformal `TP2` (`6.0 * ATR`)** and locks **`Profit Lock = max(BE+Fee +1.00%, TP1)`** (`4–5 ATR` breathing room!), letting the `35%` Core Runner compound to **Conformal `TP3` (`12.0 * ATR`)**.
     - **Persistent Full-History Counters & Strict Live-Backtest Parity**: Preserves all-time `net_sharpe`, `win_rate` (`WR_exit`), and `position_win_rate` (`WR_pos`) across rolling JSON reloads, and enforces 100% identical Bear/Crunch cash abstention in live daily cycles.
2. **Dual-Mode In-Browser Backtester (`site/js/v7_bracket_backtester.js` — Exact Python Parity `atol <= 1 VND`)**:
   - **Portfolio Mode (`★ MAVE-Q v7.3 Portfolio`)**: Replays out-of-sample causal neural signals across all 30 VN30 equities: **T+2.5 Apex-Conformal (`+94.51%` Return, `Sharpe +0.908`, `-17.15%` MaxDD, `80.77%` Exit Win Rate)** and **Intraday Same-Day ATC Mode (`+15.08%` Return, `83.21%` Win Rate, `-5.68%` MaxDD)**.
   - **Single-Stock Mode (`FPT`: `+80.62%` Return, `Sharpe +0.695`, `87.88%` Win Rate, `12.3 ms`)**.
3. **8-Unit Attention-NAS (`CPCV PBO = 0.1333 < 0.15`), 10-Bot 1B VND Arena & 24/7 Circadian Ops**:
   - Evaluates 18 topologies across 8 causal attention/SSM units over 15 CPCV splits (`global_pbo = 0.1333 < 0.15`), competes live against 9 rival bots, and deploys automatically to `/`, `/v7.3/`, `/v7/`, and `/v8/` via GitHub Actions.

---

## Verified Real Vietnam Market & Backtester Results (`2019–2026`, `is_synthetic=false`)
Full net-of-cost empirical evaluation (`59,958` real daily bars across 30 HOSE/HNX equities + `VNINDEX`, 15bps commission, 10bps sell tax, spread + sqrt impact; `1,000,000,000 VND` starting capital):

| Mode / Benchmark Target | Final NAV (VND) | Total Return (%) | Exit Win Rate / Pos Win Rate | Net Sharpe | Max Drawdown | Closed Exits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAVE-Q v7.3 Arena` (`#1/10` Bots, `2019–2026` Walk-Forward)** | **`1,693,897,298 ₫`** | **`+69.39%`** *(2.2× v8.0)* | **`82.12%`** *(Pos: `58.11%`)* | **`+0.846`** | **`-20.66%`** | `179` *(74 pos)* |
| **`Backtester: MAVE-Q v7.3 Portfolio` (`T+2.5 Apex-Conformal`)** | **`1,945,081,713 ₫`** | **`+94.51%`** *(3.7× v8.0)* | **`80.77%`** | **`+0.908`** | **`-17.15%`** | `208` |
| **`Backtester: MAVE-Q v7.3 Portfolio` (`Intraday T+0 + ATC`)** | **`1,150,811,738 ₫`** | **`+15.08%`** | **`83.21%`** | **`+0.526`** | **`-5.68%`** | `137` |
| **`Backtester: Single-Stock FPT` (`12.3 ms`)** | **`1,806,166,159 ₫`** | **`+80.62%`** | **`87.88%`** | **`+0.695`** | **`-21.05%`** | `33` |
| *Rejected Experimental `v8.0` (Premature BE Choke + Same-Bar Bug)* | *`1,314,432,520 ₫`* | *`+31.44%`* | *`81.25%`* | *`+0.442`* | *`-18.28%`* | *`528`* |
| *Old Naive Backtester (`v6/v7` Baseline on `FPT`)* | *`832,263,833 ₫`* | *`-16.77%`* | *`64.22%`* | *`-0.009`* | *`-53.43%`* | *`92`* |
| *9 Rival Bots (`Turtle`, `Ichimoku`, `ChoBot`, `SixAgent`...)* | *`84M – 432M ₫`* | *`-56.79% .. -91.52%`* | *`33.0% – 58.6%`* | *`-0.44 .. -1.39`* | *`-67.3% .. -92.0%`* | *`117–884`* |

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
