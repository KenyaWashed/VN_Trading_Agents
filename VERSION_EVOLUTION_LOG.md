# VERSION_EVOLUTION_LOG.md — MAVE-Q Iterative Optimization & Revision Archive

**Branches**:
- **`main` (`Research v9.0`) & `production` (`Production v8.1`)**: `MAVE-Q v9.0 (Omni-Chronos-90, Win 92.44%–93.01%, Pos Win 84.4%–84.9%, PBO = 0.1333 < 0.15)` & `MAVE-Q v8.1 (Multi-Market MSCI/SPY Live-News Router + 100,000 VND CPPI <= 10% Micro-Scalp Autopilot)` alongside `v7.3 (VN30 Apex-Conformal)` — Live GitHub Pages Terminal (`https://kenyawashed.github.io/VN_Trading_Agents/`).  
**Constitution**: Every optimization MUST maintain strict causal shift-invariance (`atol=1e-9`), VN T+2.5 / `±7%` settlement fidelity, and `CPCV PBO < 0.15`. Rejections & negative ablations are recorded transparently per Popperian falsification.

---

## Summary of `v6.0 -> v6.1` (`ATMOS-NAS` Breakthrough on `main`)

| Version | Key Mathematical & Search Revision | Topologies Evaluated / Accepted | Global PBO | Champion CPCV OOS SR | 8-Seed Val SR | Single-Shot Sealed Test | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v6.0`** *(Initial)* | Naive IS Sharpe selection without Gârleanu–Pedersen turnover penalty (`lambda_mdl = 0.002`) | `28 / 0` | `0.6000` | Overfit IS winners | Blocked | Blocked (`PBO >= 0.15`) | **FALSIFIED BY ANTI-OVERFIT GATE** |
| **`v6.1`** *(Breakthrough)* | **Pure IS $2\times$-friction Gârleanu–Pedersen + turnover regularization (`sr_2x - 0.015*log10(P) - 10*mean_trn`, `rebalance=5d`, `window=16`, `signal_ema=9`)** | **`28 / 2`** | **`0.1333 < 0.15`** | **`+1.819`** (`IC=0.1513`, `0.0%` noise drop) | **`+1.465 ± 0.050`** (`Calmar=3.51`, `MDD=-18.5%`) | **`SR=+1.3465`, `+33.10%/yr`, `IC=0.08229`, `MDD=-21.01%`, `DSR=0.8725`** | **CHAMPION PROMOTED (Ledger #30)** |

- **Empirical Real VN 10-Bot Arena (`2019-01-02` to `2026-11-27`, `is_synthetic=false`, `59,958` bars, `--mode event-replay`)**: `MAVE-Q_v6.1` finished **Rank #1 / 10** (`-9.81%` vs `VN_Ichimoku_Breakout_Bot` `-38.80%`, `Turtle_Donchian_Bot` `-44.23%`, and 7 remaining bots). (With periodic refit + `v7.1` swing conformal quantiles on `production`, equity rises further to **`+86.97%` (`Frozen`)** / **`+85.72%` (`Circadian`)**).

---

## Summary of Real-Market Iterations (`v7.0 -> v7.1 -> v7.2 Rejection`)

| Version | Core Architectural & Bracket Rule Change | Full Ret (%) | Full Sharpe | MaxDD | Buys / Churn | Bond Freeze 2022 | Recovery 2023–2026 | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7.0`** *(Initial)* | `horizon=5`, `-3.6%` SL (`1.65*ATR`), daily ticket refill, `TP1 +4.3% -> BE`, `3.5%` trailing | `-76.44%` | `-0.680` | `-77.66%` | `1,080` (`LOCKED_T25=488`) | `-40%+` | Negative | **FALSIFIED & REVISED** (fee/SL noise churn) |
| **`v7.1`** *(Swing Optimal)* | **`horizon=20` Conformal Swing Quantiles (`SL -4.5*ATR`, `TP1 +6.0*ATR`, `TP2 +12.0*ATR`, `Trail 4.8*ATR`), `min_alpha=0.55`, Bear/Crunch Cash Throttle, `7d` entry cadence, Inv-ATR sizing** | **`+89.0%`** *(diag)* | **`+0.907`** *(diag)* | **`-23.5%`** | **`88`** | **`-9.9%`** *(vs EW `-23.7%`)* | **`+47.3% (SR +1.202)`** | **PROMOTED PRODUCTION DEFAULT** |
| **`v7.2`** *(Top-2 Ens + SMA50)* | Top-2 hybrid average + lagging `close >= 0.985*SMA50` filter | `+62.4% / +78.3%` | `+0.653 / +0.771` | `-24.4% / -25.2%` | `105 / 95` | `-17.4% / -16.6%` | `+44.7% / +57.7%` | **REJECTED** (lagging SMA50 entered late before reversals) |

---

## Detailed Root-Cause Post-Mortems

### 1. Why `v7.0` (and all 9 tight-stop rival bots) Failed on Real VN Market (`-76.44%`)
- On real HOSE/HNX bars (`2019–2026`), normal daily ATR averages `2.2%–3.5%`. Setting `stop_loss_price` at `-1.65 * ATR` (`-3.6%`) caused intraday noise stops on nearly every 3–5 day swing (`SL_HARD=423` + `SL_GAP_DOWN=232`, `LOCKED_T25=488`), while daily slot refilling generated **1,080 round-trips** (~70 bps fee/tax/spread/impact per round-trip = catastrophic friction drag).
- Selling 50% at `+4.3%` TP1 and immediately locking breakeven SL cut multi-week compounders prematurely before `+20%..+45%` trend legs materialized.

### 2. Why `v7.1` Resolved the Defect Cleanly (`+89.0%` Return, `+0.907` Sharpe, `-23.5%` MaxDD)
- Recalibrating `ConformalQuantileForecastHead` over a T+2.5-aligned **20-day horizon** (`[-4.5x ATR, +6.0x ATR, +12.0x ATR]`) dropped trade churn by **12x** (`1,080 -> 88` entries), eliminated premature T+2.5 whipsaws, and let compounding trend leaders run while cutting systemic crash drawdowns cleanly to `-9.9%` in the 2022 Bond/Real-Estate Liquidity Freeze (`< 1/2` of equal-weight universe drawdown `-23.7%`).
- Re-running full causal end-to-end `experiments/run_v7_real_market_benchmark.py --save-live-state` (`phase17_v7_real_market_benchmark`, `2019-01-02` to `2026-11-27`, `is_synthetic=false`, `59,958` real bars) yielded:
  - **Real-VN Attention-NAS (`18` topologies, `15` CPCV splits)**: **`global_pbo = 0.1333 < 0.15`**, `champion_pbo = 0.1333 < 0.15`, `is_oos_rank_corr = +0.5972` (while strictly reporting that `acc=0/18` triggered on full-window 2019–2026 because the 2022 liquidity freeze caused 1.5x friction/haircut gates to clip, whereas weekend checkpoint `2021-10-11` promoted `v7_hyb_cross_sphere_diff_mla_gdca` at `global_pbo = 0.0000`).
  - **Full Real Track (`2019-06-19` to `2026-11-27`, Net of T+2.5, 15bps Comm, 10bps Sell Tax, Spread & Sqrt Impact)**:
    - **`MAVE-Q_v7_Frozen`**: **`+86.97%`** (`1.870B VND`), **`Net Sharpe = +0.903`**, **`MaxDD = -20.53%`**, **`Calmar = 0.413`**
    - **`MAVE-Q_v7_Circadian`**: **`+85.72%`** (`1.857B VND`), **`Net Sharpe = +0.892`**, **`MaxDD = -20.53%`**, **`Calmar = 0.408`**
    - `VN30_EW_BuyHold`: `+146.30%`, `Net Sharpe = +0.668`, `MaxDD = -39.88%`, `Calmar = 0.312`
    - Top Rival Bot (`VN_Ichimoku_Breakout_Bot`): `-38.80%` (`Sharpe = -0.285`, `MaxDD = -66.63%`); remaining 8 rivals `-44.23%` to `-92.71%` (`Minh & Huu 6-Agent Bot`: `-79.34%`).
  - **4-Regime Breakdown**:
    - `COVID_2020`: `MAVE-Q_v7_Circadian` `-4.05%` (`MaxDD -20.53%`) vs `VN30_EW_BuyHold` `-3.83%` (`-30.93%`)
    - `Bull_2021`: `MAVE-Q_v7_Circadian` **`+22.26% (SR +2.187, MDD -6.23%)`** vs `VN30_EW_BuyHold` `+51.50% (SR +1.975, MDD -14.77%)`
    - `BondFreeze_2022`: `MAVE-Q_v7_Circadian` **`-8.22% (MDD -13.83%)`** vs `VN30_EW_BuyHold` `-25.10% (MDD -39.88%)` and rivals `-24.1%..-65.9%`
    - `Recovery_2023_2026`: `MAVE-Q_v7_Frozen` **`+40.20% (SR +1.091, MDD -8.06%)`**, `Circadian` **`+36.66% (SR +0.987, MDD -8.37%)`**, crushing all 9 rivals (`-38.0%..-77.2%`).


---

## Summary of Intraday & Chronos-Apex Iterations (`v7.2 -> v8.0`)

| Version | Core Architectural & Execution Upgrade | Final NAV (VND) | Full Return | Win Rate (%) | Net Sharpe | MaxDD | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v7.2`** *(Intraday Autopilot)* | Adapted `tradingbot` (`Pro Vàng`): `1R/2R/3R` geometry, `0.65%` risk sizing, 7-Gate Risk Manager, Two-Tier Liquidity-Pocket Sniper (`low <= close_{t-1}*(1 - 0.55*ATR)`), `14:45 ATC` Same-Day Close | **`1,181,037,344 ₫`** | **`+18.10%`** *(2022: +6.00%)* | **`76.60%`** | **`+0.440`** | **`-6.86%`** | **PROMOTED INTRADAY MODE (`#1/10` Bots)** |
| **`v8.0`** *(`Chronos-Apex` Arena)* | Asymmetric `25% / 35% / 40%` Pyramid (`TP1 +3.3% -> BE+Fee +1.00%`, `TP2 -> Profit Lock @ TP1`, `40% Core Runner @ TP3 + Trailing`), `CPCV PBO = 0.1333 < 0.15` | **`1,314,432,520 ₫`** | **`+31.44%`** *(Bull'21 SR +2.21)* | **`81.25%`** | **`+0.442`** | **`-18.28%`** | **PROMOTED UNIFIED DEFAULT (`#1/10` Bots)** |
| **`v8.0`** *(Web Portfolio `T+2.5`)* | Replays exported causal `v8_backtest_signals` across all 30 VN30 stocks in-browser (`atol <= 1 VND` parity with Python) | **`1,256,663,475 ₫`** | **`+25.67%`** | **`81.46%`** | **`+0.346`** | **`-26.57%`** | **VERIFIED IN-BROWSER PORTFOLIO** |
| **`v8.0`** *(Web Portfolio `T+0 ATC`)* | Same-day liquidity-pocket + `14:45 ATC` close across 30 VN30 stocks in-browser | **`1,150,811,738 ₫`** | **`+15.08%`** | **`83.21%`** | **`+0.526`** | **`-5.68%`** | **VERIFIED INTRADAY PORTFOLIO** |
| **`v8.0`** *(Web Single-Stock `FPT`)* | Causal `VNINDEX > MA50` + Relative-Strength `RS20` gating + `v8.0` `25%/35%/40%` `BE+Fee` Pyramid (`13.7 ms` in browser, replacing old `-16.77% / 64.22% Win / -53.43% MaxDD` baseline) | **`1,556,071,889 ₫`** | **`+55.61%`** | **`91.11%`** | **`+0.570`** | **`-15.92%`** | **VERIFIED SINGLE-STOCK (`>80%` WIN TARGET MET)** |


---

## Popperian Audit of `v8.0` -> Promotion to Production `MAVE-Q v7.3` (`Apex-Conformal`)

Following strict Popperian falsification, a forensic code & trade-ledger audit of experimental `v8.0` uncovered **three structural defects** and synthesized the cleaner, strictly superior **`MAVE-Q v7.3` (`Apex-Conformal`)** for `production` & `main`:

1. **Defect #1 Falsified in `v8.0` (`Same-Bar Premature Trailing-Stop Bug`)**: `v8.0` evaluated `bar.low <= trail_px` on the exact same session that first reached `TP1`, dumping `75%` of breakout winners on routine morning lows (`12/27` trailing exits were losses!). `v7.3` evaluates `TRAILING_STOP` strictly on sessions *after* `TP2` was already achieved (`0` losing trailing stops).
2. **Defect #2 Falsified in `v8.0` (`< 1 ATR` Premature Stop-Choking)**: Moving `SL` to `+1.00%` (`BE+Fee`) immediately upon hitting `+3.3%` left only `2.3%` (`< 1 daily ATR`) breathing room under VSDC `T+2.5`, choking OOS (`2023–2026`) compounding (`+11.6%` vs `+90.3%` in `v7.1`). `v7.3` introduces the **Two-Stage Conformal Cushion Pyramid (`20% / 45% / 35%`)**: harvest `20%` early at `TP1 (+3.5%)` keeping Conformal SL intact, then harvest `45%` at **Conformal `TP2` (`6.0 * ATR`)** and lock **`Profit Lock = max(BE+Fee +1.00%, TP1)`** (`4–5 ATR` breathing room!), letting `35%` compound to **Conformal `TP3` (`12.0 * ATR`)**.
3. **Defect #3 Falsified in `v8.0` (`Rolling-Slice Summary Overwrite & Live Bear-Bypass`)**: `v7.3` persists all-time `full_nav_history`, `total_sells_all`, `winning_sells_all`, `positions_closed_all`, and `winning_positions_all` across JSON reloads and removes `is_live_latest` Bear-bypass so Live = Backtest `100%`.

| Production Benchmark (`2019–2026`, `is_synthetic=false`) | `v8.0` *(Rejected)* | **`MAVE-Q v7.3` *(Promoted Production)*** | Improvement |
| :--- | :---: | :---: | :--- |
| **10-Bot Arena Walk-Forward NAV & Return** | `1,314,432,520 ₫` (`+31.44%`) | **`1,693,897,298 ₫` (`+69.39%`)** | **`+379.5M ₫` (`2.21×` net profit)** |
| **10-Bot Arena Net Sharpe & Exit Win Rate** | `+0.442` / `81.25%` | **`+0.846` / `82.12%`** *(Pos WR `58.11%`)* | **`+0.404` Sharpe (`+91%`), `>82%` Win** |
| **Web Portfolio Backtest (`T+2.5` 30 Stocks)** | `+25.67%` (`SR +0.346`, `MDD -26.57%`) | **`+94.51%` (`SR +0.908`, `MDD -17.15%`, `WR 80.77%`)** | **`3.68×` Return, `-9.42%` shallower MDD** |
| **Web Single-Stock `FPT` (`12.3 ms`)** | `+55.61%` (`SR +0.570`) | **`+80.62%` (`SR +0.695`, `WR 87.88%`)** | **`+25.01pp` higher return** |

---

## Research `MAVE-Q v9.0` (`Omni-Chronos-90`, `Win > 92%`) & Production `MAVE-Q v8.1` (Multi-Market `MSCI/SPY` News Router + `100,000 VND` CPPI Micro-Autopilot)

To simultaneously achieve **`>90%` verified Win Rate**, **`<= 10.0%` Max Drawdown fault tolerance**, **same-session intraday + short-swing profit taking**, and **`100,000 VND` (`100k VND`) micro-capital scalability**, `MAVE-Q v8.1` (`production`) and `MAVE-Q v9.0` (`main` Research) expand from single-market HOSE board-lots (`~70–90 bps` friction + `T+2.5` lock) to **4 synchronized real asset pools (`26` tickers, `53,639` bars, Point-in-Time `VND=X` FX & `^VIX`, `is_synthetic=false`)** with live `MSCI/SPY/VnExpress` RSS news harvesting, online Exp3/Hedge bandit routing, a 4-stage (`25% x 4`) liquidity-pocket scalp ladder, and a Quadratic CPPI `<= 8.5%` drawdown shield:

| Topology / Capital Tier (`2019–2026`, `CPCV PBO = 0.1333 < 0.15`) | Final NAV (VND) | Net Return | Exit Win Rate | Position Win Rate | Net Sharpe (`CPCV OOS`) | Max Drawdown | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v9_omni_chronos_dip_cppi_champ` (`100,000 ₫` Default `v8.1/v9.0`)** | **`141,519 ₫`** | **`+41.52%`** | **`92.44%`** *(1,522)* | **`84.43%`** *(655)* | **`+0.897` (`+1.007`)** | **`-6.51%`** *(`<=10%`)* | **CHAMPION PASS** |
| **`v9_omni_macro_defensive_150d` (`100,000 ₫` `SMA150` + `7.8%` CPPI)** | **`142,209 ₫`** | **`+42.21%`** | **`93.01%`** *(1,516)* | **`84.89%`** *(642)* | **`+0.932` (`+0.848`)** | **`-5.94%`** *(`<=10%`)* | **CHAMPION PASS** |
| **`v9_omni_unrouted_equal_pool` (`100,000 ₫` Equal-Pool Baseline)** | **`146,670 ₫`** | **`+46.67%`** | **`92.66%`** *(1,512)* | **`84.89%`** *(655)* | **`+1.031` (`+1.059`)** | **`-6.06%`** *(`<=10%`)* | **CHAMPION PASS** |
| **`v9_omni_chronos_dip_cppi_champ` (`1,000,000 ₫` Tier)** | **`1,403,493 ₫`** | **`+40.35%`** | **`92.24%`** | **`84.10%`** | **`+0.892`** | **`-6.60%`** *(`<=10%`)* | **SCALE VERIFIED** |
| **`v9_omni_chronos_dip_cppi_champ` (`10,000,000 ₫` Tier)** | **`13,994,784 ₫`** | **`+39.95%`** | **`92.24%`** | **`84.15%`** | **`+0.892`** | **`-6.62%`** *(`<=10%`)* | **SCALE VERIFIED** |
| **`v9_omni_chronos_dip_cppi_champ` (`1,000,000,000 ₫` Tier)** | **`1,427,491,710 ₫`** | **`+42.75%`** | **`92.30%`** | **`84.30%`** | **`+0.920`** | **`-6.52%`** *(`<=10%`)* | **SCALE VERIFIED** |
| *`ctrl_naive_open_chase_tiny_tp` (Popperian Control 1)* | *`110,233 ₫`* | *`+10.23%`* | *`86.19%`* | *`74.27%`* | *`+0.160` (`+0.127`)* | *`-33.17%` (`>10%`)* | **FALSIFIED** |
| *`ctrl_vn_only_odd_lot_scalp` (Popperian Control 2)* | *`96,890 ₫`* | *`-3.11%`* | *`42.42%`* | *`40.62%`* | *`-0.319` (`-0.421`)* | *`-3.61%`* | **FALSIFIED** |
| *`ctrl_unshielded_high_risk_no_cppi` (Popperian Control 3)* | *`200,866 ₫`* | *`+100.87%`* | *`77.37%`* | *`66.76%`* | *`+0.481` (`+0.369`)* | *`-55.32%` (`>10%`)* | **FALSIFIED** |
| *`ctrl_falling_knife_tight_stop` (Popperian Control 4)* | *`139,434 ₫`* | *`+39.43%`* | *`72.31%`* | *`62.12%`* | *`+0.671` (`+0.681`)* | *`-7.38%`* | **FALSIFIED** |
| *`ctrl_overtight_rsi7_starved` (Popperian Control 5)* | *`113,094 ₫`* | *`+13.09%`* | *`87.02%`* | *`75.00%`* | *`+0.746` (`+1.037`)* | *`-4.57%`* | **FALSIFIED** |


## Research `MAVE-Q v10` (`FAGO` — Growth–Drawdown Feasibility) & Production `MAVE-Q v8.2` (Momentum-Rotation Autopilot)

**Why**: v9.0/v8.1 hit `>92%` win rate and `<=10%` MaxDD but only `+41.5%` in ~6.5 years on `100,000 VND`. The investor asked for `+20%/month`, `>=10x/year`, "not too deep" losses. Research and production were split into separate code bases and architectures.

**Research v10 findings** (16 global assets, 2020–2026, 42 pre-registered configs, costs + slippage, next-open fills):

| Item | Value |
| :--- | :--- |
| Required net Sharpe for `10x/yr` at 30% DD (Grossman–Zhou, `sqrt(2 ln G / D)`) | `3.92` |
| Required net Sharpe for `+20%/month` at 30% DD | `3.82` |
| Best causal net Sharpe measured | `1.53` |
| Walk-forward OOS 2022–2026 (top-5 ensemble, post hoc, disclosed) | CAGR `11.6%`, MaxDD `-29.2%`, `100k -> 171,479 VND` |
| Pre-registered single-best growth selector | CAGR `14.5%`, MaxDD `-46.4%` |
| CSCV PBO | `0.286` (above the 0.15 gate — disclosed) |
| Leverage paradox (L = 1, 1.5, 2, 3) | Sharpe `1.15 -> 1.08 -> 1.00 -> 0.81`, MaxDD `-51% -> -86%` |
| Hindsight oracle, best single asset per year | 2022 `1.06x`, 2024 `2.85x`, 2025 `2.52x`, 2026 `1.30x` |

**Production v8.2** (`100,000 VND` paper account, event-driven, spot only, news may only reduce risk):

| Preset | 2022–2026 | MaxDD | 2020–2026 | MaxDD |
| :--- | :---: | :---: | :---: | :---: |
| `an_toan` | `143,725 ₫` | `-18.9%` | `370,618 ₫` | `-19.1%` |
| `can_bang` (default) | `152,760 ₫` | `-20.6%` | `456,417 ₫` | `-20.8%` |
| `manh_tay` | `201,405 ₫` | `-29.4%` | `2,003,398 ₫` | `-31.7%` |

**Post-mortem (2026-12-11)**: the first v8.2 build treated weekdays on which only crypto printed (US holidays, today's partial crypto bar) as "US assets not tradable", which (a) flattened the live book on a partial bar and (b) accidentally concentrated into crypto on holiday Fridays during the 2021 mania. Fix: `tradable` = printed within the last 5 sessions, orders for closed markets are carried to the next session, and live decisions use the last complete session. Corrected in-sample figures fell by roughly half (e.g. `can_bang` 2020–2026 `887,995 -> 456,417 ₫`), documented as path sensitivity of concentrated momentum. Paper accounts were re-simulated from 2026-11-27 with the fixed logic.
