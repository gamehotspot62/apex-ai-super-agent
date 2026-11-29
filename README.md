# APEX — Adaptive Predictive Execution & Market Intelligence

**APEX AI Super Agent** is a modular, scientifically validated quantitative market intelligence and algorithmic trading research platform built in **Python** and **MQL5** for **XAUUSD (Gold)**, **BTCUSD (Bitcoin)**, and **USOIL (WTI Crude Oil)** on **Exness MetaTrader 5 (Windows)**.

> **Safety Default:** APEX ships in **`INTELLIGENCE` Mode** with `allow_live_execution: false` and `InpRequireDemoAccount = true`. No automated orders can be executed without explicit user authorization and passing both Python and MQL5 independent risk controls.

---

## Architecture Overview

| Layer | Module / Path | Purpose |
| :--- | :--- | :--- |
| **Phase I Research** | `docs/PHASE1_GLOBAL_RESEARCH_REPORT.md` | Literature synthesis (SSRN, arXiv, BIS, CME, EIA, MQL5/Exness) |
| **Phase II Data Pipeline** | `src/apex/data/acquisition.py`, `validation.py` | Multi-timeframe historical & cross-asset acquisition, UTC alignment, OHLC repair, explicit exchange vs. broker tick volume tagging |
| **Phase III Features** | `src/apex/features/pipeline.py` | Strictly causal (zero-lookahead) feature engine covering Groups A–H (structure, liquidity, OBV/MFI divergence, microstructure, Parkinson/Garman-Klass/Hurst/entropy, candlesticks, cross-asset, sessions) |
| **Phase IV Discovery** | `src/apex/discovery/leading_variables.py` | Spearman IC, Mutual Information, Granger predictability, Benjamini–Hochberg FDR, block-bootstrap CIs, redundancy pruning |
| **Phase V Labeling** | `src/apex/labeling/targets.py` | ATR Triple-Barrier, multi-horizon returns, MFE/MAE, time-to-event, volatility expansion labels |
| **Phase VI ML/DL** | `src/apex/models/trainer.py` | 6-architecture comparison (Logistic, RF, ExtraTrees, LightGBM, XGBoost, PyTorch Net), Purged K-Fold + Embargo, Sigmoid calibration, ONNX export |
| **Phase VII Regimes** | `src/apex/regime/engine.py` | 12-state hybrid Gaussian HMM + structural regime engine & dynamic ensemble weighting |
| **Phase VIII 12-Agents** | `src/apex/agents/multi_agent.py` | 12 deterministic quantitative agents coordinated by Supervisory Master Intelligence Agent |
| **Phase IX Signals** | `src/apex/signals/engine.py` | Progressive Stages 1–6 signal lifecycle + immutable append-only SQLite audit ledger |
| **Phase X Risk** | `src/apex/risk/manager.py` | Independent hard-veto risk engine (drawdown, daily/weekly loss, spread, stale data, correlation, ATR/structure SL, kill switch; zero Martingale/grid) |
| **Phase XI Validation** | `src/apex/backtesting/engine.py` | Realistic Exness event backtester (spread, slippage, swaps, next-bar open), Deflated Sharpe Ratio, Monte Carlo DD, stress tests |
| **Phase XII MT5 Bridge & EA** | `src/apex/mt5/bridge.py`, `mql5/Experts/APEX_AI_SuperAgent.mq5` | Exness auto-suffix discovery, atomic Common Files JSON channel, compiled `.ex5` EA with local RiskGuard & clean HUD |
| **Phase XIII Dashboard** | `src/apex/dashboard/server.py` | Real-time FastAPI web dashboard (`http://127.0.0.1:8787`) with explainability, kill switch, and audit trail |
| **Phase XIV Self-Learning** | `src/apex/learning/monitor.py` | PSI/KS feature drift, Brier concept drift, champion-challenger OOS gate & rollback (never auto-promotes to live) |
| **Phase XV Operations** | `scripts/*.ps1`, `config/mt5_tester_*.ini` | Windows installer, startup/shutdown, backup, Strategy Tester profiles, VPS guide |

---

## Quick Start (Windows)

```powershell
# 1. Install environment & deploy MQL5 EA
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1

# 2. Run unit & integration test suite (includes strict zero-lookahead proof)
pytest -v

# 3. Reproduce full empirical research, discovery, training & validation pipeline
python .\scripts\run_full_pipeline.py

# 4. Launch Real-Time Intelligence Dashboard & Live Bridge (Intelligence Mode)
.\scripts\start_apex.ps1
```

## Key Empirical Reports & Verification Matrix

- `docs/PHASE1_GLOBAL_RESEARCH_REPORT.md` — Scientific research prior & references
- `docs/PHASE4_LEADING_VARIABLES_REPORT.md` — Real statistical leading-variable discovery & feature rankings
- `docs/PHASE11_VALIDATION_PERFORMANCE_REPORT.md` — Honest out-of-sample model comparison, calibration & net-of-cost backtest results
- `docs/VERIFICATION_AND_LIMITATIONS.md` — Explicit verification matrix (implemented, tested, compiled, validated vs. unverified)
- `docs/INSTALLATION_AND_DEPLOYMENT_MANUAL.md` — Windows PC & VPS deployment manual
- `docs/MT5_STRATEGY_TESTER_GUIDE.md` — MT5 Strategy Tester & Exness Demo forward testing procedure
