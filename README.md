# MAVE-Q v6.1 (`ATMOS-NAS`) — Multi-Agent Vietnamese Quantitative Trading & Anti-Overfit NAS Study

> **Research Topic / Active Research Study** — Open-source quantitative finance & AI architecture research platform modeling Vietnam equity market microstructure (**HOSE/HNX T+2.5 settlement, ±7% / ±10% daily price limits, odd/board lots, 15 bps commission, 10 bps sell tax, sqrt market impact**).  
> **Not Investment Advice** · **100% Virtual VND Paper-Trading Simulation** · **Zero Real Brokerage Routing**

---

## Dual-Branch Architecture (`main` vs `production`)

| Branch | Focus | Key Milestones & Verified Results |
| :--- | :--- | :--- |
| **`main`** *(this branch)* | **Scientific Research (`MAVE-Q v6.1`)**: `ATMOS-NAS` 8-unit heterogeneous attention search, 5-layer `AntiOverfitGuard`, Single-Shot `sealed_test`, Live 10-Bot Arena & GitHub Pages UI | `Evaluated = 28, Accepted = 2`, **`Global PBO = 0.1333 < 0.15`**, Champion `hyb_cross_diff_mla_kan_gdca` (`CPCV OOS SR = +1.819`), `8-seed Val SR = +1.465 ± 0.050`, **`Single-Shot Sealed Test` (Entry #30): `Net Sharpe = +1.3465`, `+33.10%/yr`, `IC = 0.08229`, `MaxDD = -21.01%`, `DSR = 0.8725`** |
| **`production`** | **Deployable Terminal (`MAVE-Q v7.1`)**: 20d Conformal Swing Brackets, Weekend Circadian Self-Improvement, Real VN Benchmark (`2019–2026`), Auth + VietQR/PayOS/Stripe Billing & Docker/Render | **`MAVE-Q_v7_Circadian` `+85.72%` (`SR = +0.892`, `MDD = -20.53%`)** & **`MAVE-Q_v7_Frozen` `+86.97%` (`SR = +0.903`)** net of all real VN T+2.5 costs vs 9 rival bots (`-38.80%..-92.71%`); `73/73` pytest passed |

See [VERSION_EVOLUTION_LOG.md](VERSION_EVOLUTION_LOG.md) and [ARCHITECTURE_EVOLUTION_AND_PROOFS.md](ARCHITECTURE_EVOLUTION_AND_PROOFS.md) for mathematical proofs and honest negative-control / falsification logs (`v6.0 PBO = 0.6000` rejected; `v7.0 -76.44%` revised; `v7.2` SMA50 filter rejected).

---

## Core Scientific Innovations (`MAVE-Q v6.1`)

1. **5-Layer `AntiOverfitGuard` (`src/vn_rsi/benchmarks/anti_overfit.py`)**:
   - **15-Path Combinatorial Purged CV (`CPCV`, $N=6, k=2$)** with 5-day purge & 5-day embargo strictly isolated inside `search`.
   - **Probability of Backtest Overfitting (`PBO < 0.15`)**: Gârleanu–Pedersen $2\times$-friction + turnover-regularized in-sample selection cuts search overfitting from `0.6000` (`v6.0`) to **`0.1333`** (`v6.1`).
   - **Popperian Falsification**: Rejects unregularized/bloated controls (`Haircut` up to `11.9%`), Gaussian noise instability ($\sigma=0.10$), and `1.5×`/`2.0×` friction failures (`logs/v6_nas_falsified_topologies.jsonl`).
2. **8-Unit Heterogeneous Attention Search (`src/vn_rsi/models/attention_nas.py`)**:
   - Unified causal `(B, T, D) float32` primitives: `DiffAttnUnit`, `MLAUnit`, `GDCAUnit`, `GLADeltaUnit`, `HypersphereQKNormUnit`, `CrossVariateStockAttnUnit`, `Mamba2SSDUnit`, `KanSplineSwiGLUUnit` (`HardwareSafetyGuard < 1.2 GB` local RAM + PyTorch `nn.Module` mirror).
3. **Real VN Market Feed (`2019–2026`) & Live 10-Bot Arena (`src/vn_rsi/live_arena/`)**:
   - Reconciled 30 HOSE/HNX bluechips + `VNINDEX` (`2019-01-02` to `2026-11-27`, `is_synthetic=false`, `59,958` bars) via `scripts/fetch_real_vn_data.py`.
   - `StatefulT25Blotter` (`PENDING_T0 -> PENDING_T1 -> PENDING_T2 -> AVAILABLE_T25`) + SHA-256 hash-chained `logs/live_forward_signals.jsonl` ranking `MAVE-Q_v6.1` **#1 / 10** (`-9.81%`) over 9 causal rival bots (`-38.80%` to `-92%+`).
4. **Interactive Zero-Server Web App (`site/`) & Automated Manuscript (`paper/verify_paper.py`)**:
   - TradingView Lightweight Charts candlestick terminal + in-browser `<50ms` VN T+2.5 bracket backtester + automated GitHub Pages workflow (`.github/workflows/deploy_github_pages.yml`).
   - Provenance-locked LaTeX paper compiled end-to-end with `tectonic` (`paper/main.pdf`).

---

## Quickstart & Reproducibility (`< 1.2 GB` RAM CPU Safe)

```bash
# 1. Setup virtual environment
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Run MAVE-Q v6.1 ATMOS-NAS hyper-search (search + validation + OOD ONLY)
python experiments/run_v6_architecture_search.py --dev --min-topologies 26

# 3. Fetch real VN market snapshot (2019-2026) & run causal 10-Bot Arena
python scripts/fetch_real_vn_data.py --allow-fallback --overwrite
python scripts/run_live_bot_arena.py --mode live-step
python scripts/run_live_bot_arena.py --mode event-replay

# 4. Export static web JSON bundles & preview locally under /VN_Trading_Agents/
python scripts/export_web_bundles.py
python scripts/preview_github_pages.py --check

# 5. Regenerate paper tables, figures, & verify LaTeX + provenance + tectonic PDF
python experiments/build_report.py
python experiments/build_figures.py
python paper/verify_paper.py

# 6. Full CI Gate (ruff + mypy + full pytest suite + verify_paper.py)
python scripts/ci_check.py
```

---

## Tuyên Bố Khoa Học & Giới Hạn Thực Nghiệm (Honest Disclosures)

- **Single-Shot Seal**: `EvaluatorSeal` SHA-256 (`4a0f5ad3...`) & append-only `logs/sealed_test_ledger.jsonl` enforce single-shot evaluation per frozen candidate (`30` historical entries across v1–v6.1).
- **Survivorship Disclosure**: Historical Yahoo Finance `.VN` / `vnstock` real-market feeds (`2019–2026`) cover currently listed liquid VN30/HOSE-HNX tickers (`delisted_symbols = []`), whereas deterministic synthetic CI suites explicitly stress-test synthetic delisted/halted tickers (`require_delisted = True`).
- **Simulation Only**: No real-money brokerage order routing or financial/investment advisory claims.

---

## License & Citation

MIT License — Research & educational benchmarking only.
