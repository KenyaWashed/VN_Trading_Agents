<div align="center">

# MAVE-Q v7.2 (`production`): Intraday Same-Day Autopilot, Attention-NAS (`PBO < 0.15`) & TradingView Terminal

[![License: MIT](https://img.shields.io/badge/License-MIT-00C853?style=for-the-badge)](LICENSE)
[![Branch: production](https://img.shields.io/badge/Branch-production%20v7.2-0EA5E9?style=for-the-badge)](#quickstart)
[![Real VN Data](https://img.shields.io/badge/Real%20VN%20Data-2019--2026%20(59.9k%20bars)-10B981?style=for-the-badge)](#verified-real-vietnam-market-results-20192026)
[![CPCV PBO](https://img.shields.io/badge/CPCV%20PBO-0.1333%20(%3C%200.15)-7C3AED?style=for-the-badge)](#whats-inside-mave-q-v72-production)
[![Research Topic](https://img.shields.io/badge/Scope-Research%20Topic%20%7C%201B%20VND%20Paper%20Trading-DC2626?style=for-the-badge)](#disclaimer--tuyên-bố-pháp-lý--khoa-học)

**Research Topic / Đề tài nghiên cứu & Production Paper-Trading Prototype**: *MAVE-Q v7.2 (Intraday Same-Day Buy-Zone Autopilot, Stepwise `1R/2R/3R` Partial Exits, 7-Gate Risk Filter, & 8-Unit Attention-NAS under Real Vietnamese Microstructure `2019–2026`)*  
**Author**: **Tran Duy Khang** ([@KenyaWashed](https://github.com/KenyaWashed)) | **Research Branch**: [`main` (v6 ATMOS-NAS)](https://github.com/KenyaWashed/VN_Trading_Agents/tree/main) | **Live Pages**: `https://kenyawashed.github.io/VN_Trading_Agents/v7/`

</div>

---

## Disclaimer / Tuyên Bố Pháp Lý & Khoa Học
Strictly a **Research Topic & Virtual Paper-Trading Prototype (`1,000,000,000 VND` Virtual Accounts)** — **ZERO real-money brokerage order routing (`LIVE_BROKER_ENABLED=false`)** and **NOT investment advice**. Self-hosted User Auth & VietQR/PayOS/Stripe Checkout operate strictly with owner-supplied `.env` merchant keys (defaulting safely to Sandbox Mode).

---

## What's Inside `MAVE-Q v7.2` (`production` — Intraday Same-Day Edition)
1. **Tradingbot-Adapted Intraday Execution (`Đánh & Chốt Cổ Phiếu Trong Ngày`)**:
   - Replaces wide multi-week swing brackets (`v7.1` `TP +10%..+45%`, `SL -8%..-14.5%`) with **tight single-session Buy-Support Zones** (`Entry` width `~2.0%`, `SL ~ -3.3%..-4.4%`, `TP1 / TP2 / TP3` strictly inside HOSE `±7%` daily limits) adapted from `tradingbot` (`XAUUSD Autopilot` / `Pro Vàng`).
   - **Stepwise Intraday Position Lifecycle (`paper_broker.py`)**:
     - **Anti-FOMO & Crash-Gap Guards**: Cancels tickets automatically if `09:15 ATO` gaps above `Entry High` or crashes below `Entry Low`.
     - **`TP1_PARTIAL` (`1R`)**: Closes `50%` of shares and immediately shifts Stop-Loss to **Breakeven (`+0.25%`)**.
     - **`TP2_PARTIAL` (`2R`)**: Closes `50%` of remaining shares and locks Stop-Loss at **`TP1` (`Profit Lock`)**.
     - **`TP3_FULL` (`3R`) & Mandatory `EOD_SAME_DAY_CLOSE` (`14:45 ATC`)**: Closes 100% of remaining non-floor-trapped shares at `ATC` (`0` overnight inventory carried across sessions).
   - **7-Gate Pre-Trade Risk Filter (`IntradayRiskManager`)**: Enforces signal freshness, geometry sanity (`check_intraday_geometry`), `-2.5%` daily loss cap, max concurrent sniper slots, 3-losing-day streak cool-down, ceiling R:R headroom, and `floor()` 100-share board-lot risk sizing (`compute_vn_risk_shares`).
2. **8-Unit Attention-NAS (`CPCV PBO = 0.1333 < 0.15`) + Two-Tier Liquidity-Pocket Sniper**:
   - Evaluates 18 topologies across 8 causal primitives (`DiffAttn`, `MLA`, `G-DCA`, `GLA-Delta`, `HypersphereQKNorm`, `CrossVariateStockAttn`, `Mamba2SSD`, `KanSplineSwiGLU`) over 15 CPCV splits (`N=6, k=2`) -> **`global_pbo = 0.1333 < 0.15`**.
   - Combines Attention-NAS cross-sectional alpha with strictly causal EOD capitulation washout (`Tier 1`) and uptrend leader ATO liquidity-pocket absorption (`Tier 2`) to overcome HOSE's `~0.68%` round-trip fee + sell-tax drag.
3. **TradingView Blueprint/Dark UI (`site/`), `<50ms` Parity JS Backtester & 24/7 Circadian Ops**:
   - 6 interactive bilingual (VI/EN) screens with `Entry / TP1 / TP2 / TP3 / SL` chart overlays, exact Python-vs-NodeJS VND parity (`atol <= 1.0 VND` in both `intradaySameDay` and legacy `T+2.5` modes), self-hosted Auth + VietQR/PayOS HMAC billing, and GitHub Actions automation.

---

## Verified Real Vietnam Market Results (`2019–2026`, `is_synthetic=false`)
Full net-of-cost empirical evaluation (`59,958` real daily bars across 30 HOSE/HNX equities + `VNINDEX`, 15bps commission, 10bps sell tax, spread + sqrt impact; `1B VND` starting capital, `100%` same-day intraday execution):

| Strategy / Bot | COVID '20 Ret (SR) | Bull '21 Ret | Bond Freeze '22 Ret (SR) | 2023–2026 Ret (SR) | Full Track Ret (%) | Full MaxDD | Full Calmar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VN30_EW_BuyHold` *(Overnight Benchmark)* | -3.83% (-0.091) | +51.50% | -25.10% (-0.838) | +45.74% (+0.593) | +146.30% | -39.88% | +0.312 |
| **`MAVE-Q v7.2 Intraday (Pro Vàng Rules)`** | **+3.93% (+0.985)** | -2.68% | **+6.00% (+1.155)** | **+8.85% (+0.469)** | **+18.10%** *(76.6% Win)* | **-6.86%** | **+0.319** |
| `Turtle_Donchian_Bot` *(Intraday)* | -8.37% (-2.628) | -23.50% | -16.37% (-3.575) | -62.10% (-4.189) | -82.12% | -82.17% | -0.244 |
| `ChoBot_Style_Swing_Bot` *(Intraday)* | -10.77% (-2.438) | -22.63% | -26.52% (-4.504) | -79.13% (-5.556) | -91.91% | -91.91% | -0.303 |
| `VN_Ichimoku_Breakout_Bot` *(Intraday)* | -21.63% (-4.175) | -28.00% | -42.79% (-4.625) | -86.72% (-5.583) | -97.48% | -97.49% | -0.390 |
| `SixAgent_PricePred_VN_Bot` *(Minh & Huu)* | -30.20% (-5.187) | -41.94% | -51.22% (-5.999) | -91.92% (-7.377) | -99.20% | -99.21% | -1.008 |

*(Empirical takeaway: Naive daily market-open intraday bots lose `-82.1%` to `-99.2%` on HOSE due to `~0.68%` round-trip fee + tax churn. By filtering strictly for morning liquidity-pocket pullbacks with `TP1->Breakeven / TP2->Lock / ATC` exits, `MAVE-Q v7.2` achieves `#1/10` Arena NAV `1.181B VND`, `76.6%` win rate, positive `+6.00%` profit during the 2022 Bond Freeze crash, and cuts Max Drawdown `5.8x` from `-39.88%` to `-6.86%` with zero overnight holding.)*

---

## Quickstart
```powershell
# 1. Sync lawful real VN bars (vnstock / Yahoo .VN / Parquet cache) & run v7.2 intraday brain
.venv\Scripts\python.exe scripts\sync_daily_market_data.py --allow-fallback
.venv\Scripts\python.exe scripts\run_v7_daily_or_weekend.py --auto-calendar

# 2. Export TradingView Web bundles & launch local terminal (with Auth + VietQR Billing UI)
.venv\Scripts\python.exe scripts\export_v7_site_data.py
.venv\Scripts\python.exe scripts\serve_v7_dashboard.py --port 8765

# 3. Verify ruff + mypy + all v7.2 unit & Py/JS parity tests + HTTP smoke check
.venv\Scripts\python.exe scripts\serve_v7_dashboard.py --check
```

---

## Key Files (`production` branch — `v7.2`)
- `src/vn_rsi/models/maveq_v7_engine.py` — 8-Unit Attention-NAS (`PBO = 0.1333 < 0.15`), `check_intraday_geometry`, `risk_reward_intraday_take_profits`, `ConformalQuantileForecastHead`
- `src/vn_rsi/v7_production/paper_broker.py` — `VirtualPaperBroker` (`intraday_same_day=True`), `IntradayRiskManager` (7-Gate Risk Filter), `compute_vn_risk_shares`, `TP1->BE / TP2->Lock / TP3 / EOD_SAME_DAY_CLOSE`
- `src/vn_rsi/v7_production/` — `circadian_daemon.py`, `rival_bots.py`, `market_calendar.py`, `tv_market_feed.py`, `billing_and_auth.py`
- `site/` — 6-screen Blueprint/Dark TradingView UI, `<50ms` `v7_bracket_backtester.js` (`intradaySameDay` parity), static `/v7/` GitHub Pages JSON bundles
