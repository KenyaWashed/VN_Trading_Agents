<div align="center">

# MAVE-Q v7.1 (`production`): Circadian Paper-Trading AI, Attention-NAS (`PBO < 0.15`) & TradingView Terminal

[![License: MIT](https://img.shields.io/badge/License-MIT-00C853?style=for-the-badge)](LICENSE)
[![Branch: production](https://img.shields.io/badge/Branch-production-0EA5E9?style=for-the-badge)](#quickstart)
[![Real VN Data](https://img.shields.io/badge/Real%20VN%20Data-2019--2026%20(59.9k%20bars)-10B981?style=for-the-badge)](#verified-real-vietnam-market-results-20192026)
[![CPCV PBO](https://img.shields.io/badge/CPCV%20PBO-0.1333%20(%3C%200.15)-7C3AED?style=for-the-badge)](#architecture--anti-overfitting)
[![Research Topic](https://img.shields.io/badge/Scope-Research%20Topic%20%7C%201B%20VND%20Paper%20Trading-DC2626?style=for-the-badge)](#disclaimer)

**Research Topic / Đề tài nghiên cứu & Production Paper-Trading Prototype**: *MAVE-Q v7.1 (Chronos-Pulse Circadian Paper-Trading AI, Conformal T+2.5 Bracket Orders, & 8-Unit Attention-NAS under Real Vietnamese Microstructure `2019–2026`)*  
**Author**: **Tran Duy Khang** ([@KenyaWashed](https://github.com/KenyaWashed)) | **Research Branch**: [`main` (v6 ATMOS-NAS)](https://github.com/KenyaWashed/VN_Trading_Agents/tree/main) | **Live Pages**: `https://kenyawashed.github.io/VN_Trading_Agents/`  
**Guides**: [**Deployment & GitHub Pages Guide**](V7_PRODUCTION_AND_GITHUB_PAGES_GUIDE.md) | [**Version Evolution (`v7.0→v7.1`)**](VERSION_EVOLUTION_LOG.md) | [**Math Proofs (`v0→v7`)**](ARCHITECTURE_EVOLUTION_AND_PROOFS.md) | [**V7 Release Summary**](V7_RELEASE_SUMMARY.md)

</div>

---

## Disclaimer / Tuyên Bố Pháp Lý & Khoa Học
Strictly a **Research Topic & Virtual Paper-Trading Prototype (`1,000,000,000 VND` Virtual Accounts)** — **ZERO real-money brokerage order routing (`LIVE_BROKER_ENABLED=false`)** and **NOT investment advice**. Self-hosted User Auth & VietQR/PayOS/Stripe Checkout operate strictly with owner-supplied `.env` merchant keys (defaulting safely to Sandbox Mode).

---

## What's Inside `MAVE-Q v7.1` (`production`)
1. **Lawful Real Empirical VN Market Feed (`2019–2026`, `is_synthetic=false`)**:
   - `VNMarketCalendar` (`Asia/Ho_Chi_Minh`, UTC+7) tracks morning/afternoon/ATC sessions, holidays (2019–2027), automatic no-bar holiday detection, and holiday-skipping **VSDC T+2.5** settlement stages.
   - `TradingViewFeedEngine` synchronizes 30 liquid HOSE/HNX equities (`VCB..NLG`) + `VNINDEX` (**59,958 real daily bars**, `DataQASuite` 4/4 verified) via 3-tier lawful public sources (`vnstock` -> Yahoo Finance `.VN` -> Parquet cache) + TradingView Webhook JSON parser (`parse_tradingview_webhook_payload`).
2. **8-Unit Attention-NAS (`CPCV PBO < 0.15`) & 20-Day Conformal Swing Brackets**:
   - Evaluates 18 topologies across 8 causal primitives (`DiffAttn`, `MLA`, `G-DCA`, `GLA-Delta`, `HypersphereQKNorm`, `CrossVariateStockAttn`, `Mamba2SSD`, `KanSplineSwiGLU`) over 15 CPCV splits (`N=6, k=2`) using purely In-Sample Gârleanu–Pedersen $2\times$-friction regularization -> **`global_pbo = 0.1333 < 0.15`**, **`is_oos_rank_corr = +0.5972`** on real VN equities (`2019–2026`).
   - Iterative `v7.0 -> v7.1` self-revision resolved short-horizon stop-loss churn (`-76.44%` -> **`+85.72%`** return, **`+0.892`** Sharpe) via 20-day Split-Conformal Swing Quantiles (`Entry [Low, High]`, `TP1 50% / TP2 100% + Trailing`, `Hard SL`), Bear/Crunch cash throttling, and inverse-ATR conviction sizing.
3. **10-Bot Virtual 1B VND Arena & Circadian Weekend Self-Improvement**:
   - Competes live against 9 causal bots (`ChoBot_Style_Swing_Bot`, `Freqtrade_MACD_RSI_Bot`, `VN_Ichimoku_Breakout_Bot`, `Supertrend_ATR_Bot`, `Turtle_Donchian_Bot`, `Bollinger_Reversion_Bot`, `VSA_SmartMoney_Bot`, `Grid_DCA_Bot`, `SixAgent_PricePred_VN_Bot`).
   - Weekends & VN holidays run the 5-step Consolidation & Evolution Cycle with a mandatory **`CPCV PBO < 0.15` Promotion Gate** (automatically rejecting overfit candidates!) and SHA-256 hash-chained `logs/v7_live_signals_ledger.jsonl`.
4. **TradingView Dark UI (`site/`), `<50ms` In-Browser Backtester, Auth/VietQR & 24/7 GitHub Actions**:
   - 6 interactive bilingual (VI/EN) screens using `TradingView Lightweight Charts` with visual Entry/TP1/TP2/SL overlays, exact Python-parity JS backtester (`atol <= 1.0 VND`), self-hosted SQLite/PBKDF2 Auth + VietQR/PayOS HMAC billing (`billing_and_auth.py`), and `Dockerfile` / `render.yaml` + `.github/workflows/v7_production_circadian.yml`.

---

## Verified Real Vietnam Market Results (`2019–2026`, `is_synthetic=false`)
Full net-of-cost empirical evaluation (T+2.5 lock, `±7%` floor/ceiling blocks, 15bps commission, 10bps sell tax, spread + sqrt impact; `1B VND` starting capital):

| Strategy / Bot | COVID '20 SR | Bull '21 SR | Bond Freeze '22 Ret (MDD) | 2023–2026 SR | Full Track Ret (%) | Full Net Sharpe | Full MaxDD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VN30_EW_BuyHold` | -0.091 | +1.975 | -25.10% (-39.88%) | +0.593 | +146.30% | +0.668 | -39.88% |
| `VN_Ichimoku_Breakout_Bot` | -0.083 | +2.328 | -26.40% (-29.34%) | -1.021 | -38.80% | -0.285 | -66.63% |
| `Turtle_Donchian_Bot` | -0.291 | -0.223 | -24.11% (-28.88%) | -0.690 | -44.23% | -0.424 | -54.42% |
| `ChoBot_Style_Swing_Bot` | -0.336 | +0.480 | -27.48% (-31.14%) | -0.869 | -53.75% | -0.459 | -64.85% |
| `SixAgent_PricePred_VN_Bot` *(Minh & Huu)* | -0.834 | -0.621 | -49.61% (-55.78%) | -0.919 | -79.34% | -0.869 | -80.93% |
| `MAVE-Q v7.1 (Frozen, No Weekend RSI)` | -0.258 | +2.088 | -9.78% (-14.07%) | **+1.091** | **+86.97%** | **+0.903** | **-20.53%** |
| **`MAVE-Q v7.1 Circadian (PBO < 0.15 Gate)`** | -0.258 | **+2.187** | **-8.22% (-13.83%)** | **+0.987** | **+85.72%** | **+0.892** | **-20.53%** |

*(All 9 tight-stop rival bots lost `-38.8%` to `-92.7%` across 2019–2026 due to VN T+2.5 whipsaw churn; `MAVE-Q v7.1` preserved capital in 2022 and cut Equal-Weight Buy&Hold drawdown nearly in half while raising Full Sharpe from `+0.668` to `+0.892–0.903`.)*

---

## Quickstart
```powershell
# 1. Sync lawful real VN bars (vnstock / Yahoo .VN / Parquet cache) & run circadian brain
.venv\Scripts\python.exe scripts\sync_daily_market_data.py --allow-fallback
.venv\Scripts\python.exe scripts\run_v7_daily_or_weekend.py --auto-calendar

# 2. Export TradingView Web bundles & launch local terminal (with Auth + VietQR Billing UI)
.venv\Scripts\python.exe scripts\export_v7_site_data.py
.venv\Scripts\python.exe scripts\serve_v7_dashboard.py --port 8765

# 3. Full CI verification (ruff + mypy + all pytest + 14 LaTeX tables & tectonic PDF + EvaluatorSeal SHA-256)
.venv\Scripts\python.exe scripts\ci_check.py
```

---

## Key Files (`production` branch)
- `src/vn_rsi/models/maveq_v7_engine.py` — 8-Unit Attention-NAS (`PBO = 0.1333 < 0.15`), Conformal Swing Quantiles, `atol=1e-9` causality
- `src/vn_rsi/v7_production/` — `market_calendar.py`, `tv_market_feed.py`, `paper_broker.py`, `rival_bots.py`, `circadian_daemon.py`, `billing_and_auth.py`
- `site/` — 6-screen Dark-Glassmorphism TradingView UI, `<50ms` `v7_bracket_backtester.js`, static `github.io` JSON bundles
- `.github/workflows/v7_production_circadian.yml`, `Dockerfile`, `render.yaml`, `.env.example` — 24/7 automation & cloud deploy
- `paper/main.tex` -> `paper/main.pdf`, `ARCHITECTURE_EVOLUTION_AND_PROOFS.md` (`v0 -> v7`), `VERSION_EVOLUTION_LOG.md`, `paper/PEER_REVIEW_AUDIT.md`
