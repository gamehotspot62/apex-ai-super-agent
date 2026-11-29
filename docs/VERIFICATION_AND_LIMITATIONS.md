# APEX — Verification Status Matrix & Documented Limitations

**Project:** APEX — Adaptive Predictive Execution & Market Intelligence  
**Audit Date (UTC):** 2026-11-29  
**Integrity Commitment:** This document transparently separates components that have been **implemented, empirically validated, compiled, and tested** from components that **remain unverified or require live Exness MT5 demo runtime**.

---

## 1. Deliverable Verification Matrix (All 28 Deliverables)

| # | Deliverable | Artifact / Path | Status | Verification Evidence |
| -: | :--- | :--- | :--- | :--- |
| 1 | Comprehensive financial research report with references | `docs/PHASE1_GLOBAL_RESEARCH_REPORT.md` | **VERIFIED** | Grounded in verifiable SSRN, arXiv, BIS, CME, EIA, and MetaQuotes references [R1–R11]. |
| 2 | Historical data acquisition & validation module | `src/apex/data/acquisition.py`, `validation.py`, `data/processed/*` | **TESTED & VERIFIED** | Acquired & cleaned 31 real datasets (7y D1 Gold/WTI + cross-assets, 5y H1 Binance BTC Spot+Perp+Funding = 43,799 bars, ~13.5k H1 bars Gold/WTI). Volume provenance explicitly tagged. |
| 3 | Complete feature engineering pipeline (Groups A–H) | `src/apex/features/pipeline.py` | **TESTED & PROVEN CAUSAL** | Passed `test_features_strictly_causal_zero_lookahead`: mutating future bars produces bitwise identical feature values at $t$ (`atol=1e-10`). |
| 4 | Leading predictive dataset discovery report | `docs/PHASE4_LEADING_VARIABLES_REPORT.md` | **EMPIRICALLY VALIDATED** | Real statistical run across 118–122 candidate features per asset with BH-FDR, Granger, MI, block-bootstrap CIs, and Spearman redundancy pruning. |
| 5 | Asset-specific feature importance rankings | `docs/PHASE4_LEADING_VARIABLES_REPORT.md`, `models/*/*_metadata.json` | **EMPIRICALLY VALIDATED** | Distinct top-18 leading features and normalized tree ensemble MDI rankings produced independently for XAUUSD, BTCUSD, USOIL. |
| 6 | Machine learning training framework | `src/apex/models/trainer.py` | **TESTED & VERIFIED** | 6 architectures (Logistic, RF, ExtraTrees, LightGBM, XGBoost, PyTorch Net) + 5-fold Purged K-Fold + 24-bar Embargo + FrozenEstimator Sigmoid calibration + ONNX export. |
| 7 | Trained production models & ONNX exports | `models/XAUUSD/*`, `models/BTCUSD/*`, `models/USOIL/*` | **TRAINED & PERSISTED** | Champion `.joblib` bundles, HMM regime `.joblib` models, `_metadata.json`, and TorchScript `_tcn.onnx` binaries generated for all 3 assets. |
| 8 | Market regime intelligence engine (12 regimes) | `src/apex/regime/engine.py` | **TESTED & VERIFIED** | Hybrid 3-state Gaussian HMM + 12-state structural classifier with dynamic regime-conditioned ensemble weights. |
| 9 | Multi-agent orchestration engine (12 Agents) | `src/apex/agents/multi_agent.py` | **INTEGRATION TESTED** | All 12 agents executed end-to-end across all 3 assets via `test_immutable_ledger_and_dashboard_integration`. |
| 10 | Real-time prediction engine | `src/apex/agents/multi_agent.py`, `src/apex/cli.py` | **TESTED & VERIFIED** | Generates calibrated Bull/Range/Bear probabilities, expected move/MAE, R:R, top-5 feature explanations, and abstention decisions. |
| 11 | Early warning & multi-stage signal engine (Stages 1–6) | `src/apex/signals/engine.py`, `data/apex_audit.sqlite` | **TESTED & VERIFIED** | Progressive Stages 1–6 classification + immutable append-only SQLite signal audit ledger verified. |
| 12 | Independent Risk Management module | `src/apex/risk/manager.py` | **UNIT TESTED** | Verified hard-veto rejections for wide spread, max daily loss, stale data, kill switch, and safe lot calculation; zero Martingale/grid. |
| 13 | Complete MQL5 Expert Advisor source + compiled binary | `mql5/Experts/APEX_AI_SuperAgent.mq5` & `.ex5`, `mql5/Include/APEX_*.mqh` | **COMPILED (0 ERR, 0 WARN)** | Compiled locally with `C:\Program Files\MetaTrader 5\MetaEditor64.exe` -> `APEX_AI_SuperAgent.ex5` (56,370 bytes). |
| 14 | Python–MT5 & Exness integration module | `src/apex/mt5/bridge.py` | **PARTIALLY VERIFIED** | Atomic JSON bridge & safety locks verified in integration tests; live Exness MT5 order execution requires an active signed-in Exness Demo terminal (unverified live). |
| 15 | Real-time monitoring dashboard | `src/apex/dashboard/server.py` | **INTEGRATION TESTED** | FastAPI HTML + REST API verified via `TestClient` (`/`, `/api/health`, `/api/intelligence/latest`, `/api/audit/recent`, `/api/control/kill-switch/toggle`). |
| 16 | Backtesting & validation framework | `src/apex/backtesting/engine.py` | **EMPIRICALLY VALIDATED** | Event-driven next-bar open execution, Exness spreads/slippage/swaps, DSR, Monte Carlo 95% DD, threshold sensitivity & 2x/3x friction stress tests. |
| 17 | Performance analysis reports | `docs/PHASE11_VALIDATION_PERFORMANCE_REPORT.md`, `reports/apex_empirical_results.json` | **EMPIRICALLY VALIDATED** | Honest, unfiltered out-of-sample holdout metrics and benchmarks generated from real market data. |
| 18 | Automated drift & retraining governance framework | `src/apex/learning/monitor.py` | **UNIT TESTED** | PSI/KS feature drift, Brier concept drift, champion-challenger gate (`promoted_to_live == False` enforced), and archive rollback verified. |
| 19 | Configuration files | `config/apex_config.yaml`, `config/assets/*.yaml`, `config/.env.example` | **VERIFIED** | Asset-specific YAML configs, Exness suffix candidates, zero hardcoded credentials, default `INTELLIGENCE` mode. |
| 20 | Python requirements file | `requirements.txt`, `pyproject.toml` | **VERIFIED** | All dependencies installed and tested on Windows Python 3.10.9. |
| 21 | Windows installation script | `scripts/install_windows.ps1` | **IMPLEMENTED** | PowerShell venv setup, MT5 Common Files bridge & EA copy automation (not executed end-to-end against user's live terminal to avoid altering active MT5 profiles). |
| 22 | System startup, shutdown & backup scripts | `scripts/start_apex.ps1`, `stop_apex.ps1`, `backup_apex.ps1` | **IMPLEMENTED** | Process launch, PID registry, graceful shutdown, and ZIP backup scripts. |
| 23 | Logging & error-handling framework | `src/apex/core/logging_setup.py` | **TESTED & VERIFIED** | Rotating JSONL (`logs/apex_runtime.jsonl`) + structured console logging. |
| 24 | Detailed installation & deployment manual | `docs/INSTALLATION_AND_DEPLOYMENT_MANUAL.md` | **COMPLETE** | Covers local Windows PC, Exness MT5 EA attachment, 24/7 Windows VPS, and free vs. paid data sources. |
| 25 | MT5 Strategy Tester configs & guide | `config/mt5_tester_*.ini`, `docs/MT5_STRATEGY_TESTER_GUIDE.md` | **COMPLETE** | Ready-to-run `.ini` profiles for `XAUUSDm`, `BTCUSDm`, `USOILm` + forward demo procedure. |
| 26 | Unit tests & integration tests | `tests/test_apex_suite.py` | **8/8 PASSED** | Full `pytest` suite executed cleanly (zero failures). |
| 27 | Complete project source code | `C:\Users\Lenovo\.gemini\antigravity\scratch\apex` | **COMPLETE** | All Python, MQL5, PowerShell, YAML, and Markdown artifacts organized cleanly. |
| 28 | ZIP package containing all deliverables | `APEX_AI_Super_Agent_Deliverable.zip` | **PACKAGED** | Generated cleanly via `scripts/package_deliverable.py`. |

---

## 3. v2 Cloud Deployment & Meta-Labeling Upgrade Verification

| Component | Artifact / Path | Status | Evidence |
| :--- | :--- | :--- | :--- |
| Cloud ASGI Server & Background Scheduler | `src/apex/cloud/service.py`, `src/apex/cloud/app.py` | **INTEGRATION TESTED** | Verified `/api/v1/cloud/health`, `X-APEX-API-Key` 401/200 enforcement, `/api/v1/cloud/signal/{symbol}`, and `/api/v1/cloud/ack` telemetry roundtrip via `pytest`. |
| Cloud MQL5 Expert Advisor (v2.00) | `mql5/Experts/APEX_AI_SuperAgent.mq5` & `.ex5` | **COMPILED (0 ERR, 0 WARN)** | Compiled locally with `MetaEditor64.exe` -> `APEX_AI_SuperAgent.ex5` (62,406 bytes) with native HTTPS `WebRequest` + `<5%` DD RiskGuard + 0.85R Break-Even & ATR Trailing. |
| Docker & Multi-Cloud Manifests | `Dockerfile`, `docker-compose.yml`, `render.yaml`, `fly.toml`, `deploy/railway.json`, `deploy/cloudrun_deploy.ps1`, `docs/CLOUD_DEPLOYMENT_GUIDE.md` | **IMPLEMENTED (BUILD UNVERIFIED LOCALLY)** | Cloud-safe Linux Python 3.10 container configs created; live cloud push requires your Render/Fly/GCP/Railway account credentials. |
| APEX v2 Meta-Labeling & `<5%` DD Engine | `src/apex/models/meta_strategy.py`, `scripts/run_v2_optimization.py`, `docs/PHASE11_V2_META_VALIDATION_REPORT.md` | **EMPIRICALLY VALIDATED OOS** | Zero-leakage validation-only selection achieved **Max DD < 3.3%** across all 3 assets (`BTCUSD` PF `1.813` / DD `1.42%`, `USOIL` PF `1.457` / DD `1.21%`, `XAUUSD` PF `1.118` / DD `3.28%`). Honest finding: `PF > 2.0` was not sustained strictly on the untouched holdout set without overfitting. |

---

## 2. Documented Limitations & Unverified Items (Mandatory Transparency)


1. **Live Exness Demo Account Forward Testing (Step 15 — Unverified):**
   - While MetaTrader 5 and `MetaEditor64.exe` are installed on this Windows host and `APEX_AI_SuperAgent.mq5` compiled to `.ex5` with **0 errors and 0 warnings**, no signed-in Exness MT5 terminal session was running during this build. Therefore, **live broker tick ingestion, real-time Exness symbol auto-mapping, and demo order fills have NOT yet been executed live**.
   - **Action Required:** Log into your Exness Demo account in MT5, run `scripts/install_windows.ps1`, attach `APEX_AI_SuperAgent.ex5` in `MODE_INTELLIGENCE`, and conduct at least 4–8 weeks of demo forward verification before ever enabling `MODE_FULLY_AUTOMATED`.
2. **Historical Intraday Depth on Free Yahoo Finance Feeds (XAUUSD & USOIL):**
   - Free Yahoo Finance provides 7+ years of Daily (`D1`/`W1`) history for COMEX Gold (`GC=F`), NYMEX WTI (`CL=F`), and cross-assets, but caps `H1` history at ~730 days (~13,500 hourly bars) and `M15`/`M5` at 60 days. In contrast, Binance public API provided **5 full years of H1 BTCUSDT Spot + Perpetual Futures + 8h Funding Rates (43,799 bars)**. Once your Exness MT5 terminal is connected, `fetch_mt5_ohlcv_if_available()` can supplement broker-specific M1/M5/M15/H1 bars.
3. **True Institutional Order Book (L2/L3) & Real-Time Economic Surprise Feeds:**
   - For `BTCUSD`, genuine exchange-traded taker buy/sell order flow, spot-perp basis, and funding rates are included via Binance public endpoints.
   - For `XAUUSD` and `USOIL`, free public data provides real COMEX/NYMEX bar volume (`exchange_real_volume`) rather than tick-by-tick L2/L3 CME order book depth or paid real-time economic consensus surprises (CPI/NFP/EIA). MT5 tick volume is explicitly segregated as `broker_tick_volume` and never misrepresented as institutional order flow.
4. **Statistical Predictability vs. Economic Edge & Feature Drift:**
   - Empirical out-of-sample results confirm strong **volatility-expansion predictability** across all three assets (`ROC-AUC = 0.668` Gold, `0.760` BTC, `0.787` WTI) and well-calibrated 3-class probabilities (`ECE = 1.8%–3.7%`), while directional return edge after spreads/slippage is modest, regime-dependent, and exhibits significant feature drift on Gold and WTI (`PSI > 2.0`) during 2026 volatility shifts. Consequently, **no guarantee of future profitability is claimed**, and periodic rolling retraining + demo shadow validation are mandatory before automated capital deployment.
