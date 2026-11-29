# APEX — MetaTrader 5 Strategy Tester Configuration & Validation Guide

## 1. Included Strategy Tester Configuration Files

Pre-configured `.ini` profiles for Exness MT5 Strategy Tester are included in `config/`:
- `config/mt5_tester_xauusd.ini` (`XAUUSDm`, H1, Every Tick / 1-Min OHLC, 100ms Execution Delay)
- `config/mt5_tester_btcusd.ini` (`BTCUSDm`, H1, 100ms Execution Delay)
- `config/mt5_tester_usoil.ini` (`USOILm`, H1, 100ms Execution Delay)

## 2. Important Architectural Distinction for MT5 Strategy Tester

Because the live **APEX_AI_SuperAgent.mq5** EA consumes real-time multi-asset intelligence (COMEX/Binance/cross-asset features + calibrated 4-model Python ensemble) via the atomic Common Files JSON bridge (`Common\Files\APEX\signals\`), running `APEX_AI_SuperAgent.ex5` inside an isolated offline MT5 Strategy Tester run requires **one of two workflows**:

1. **Primary Scientific Validation (Python Walk-Forward & Event Backtester — Completed in Phase XI):**
   - Use `scripts/run_full_pipeline.py` (which uses realistic Exness spreads, slippage, swaps, next-bar open execution, purged K-Fold + embargo, and untouched chronological holdout splits).
2. **MT5 Execution & RiskGuard Verification (Strategy Tester + Demo Forward Test):**
   - **Step A (Strategy Tester Sanity Check):** Launch MT5 Strategy Tester with `config/mt5_tester_xauusd.ini` using *Every tick based on real ticks* (`Model=4` if real broker ticks are downloaded, or `Model=1` for 1-minute OHLC) and `ExecutionMode=100` (100 ms simulated latency) to verify chart rendering, RiskGuard lot calculation, trailing stop/BE execution, and zero runtime errors in the MT5 Journal.
   - **Step B (Mandatory Exness Demo Forward Test — Phase XV):** Attach `APEX_AI_SuperAgent.ex5` to `XAUUSDm`, `BTCUSDm`, and `USOILm` on an **Exness Demo** account alongside the running Python engine (`.\scripts\start_apex.ps1`). Run for at least **4–8 weeks** in `MODE_INTELLIGENCE` / `MODE_SEMI_AUTOMATED` first, auditing every immutable signal in `data/apex_audit.sqlite` against real broker fills before considering `MODE_FULLY_AUTOMATED`.
   - **Step C (Optional Native ONNX Strategy Tester Deployment):** The PyTorch neural network member of each asset's ensemble is exported to `models/<SYMBOL>/<SYMBOL>_H1_tcn.onnx` for engineers wishing to embed standalone single-asset OHLCV inference via MQL5's `OnnxCreate`/`OnnxRun` inside offline Strategy Tester runs.

## 3. Running MT5 Strategy Tester from Command Line (Windows)

```powershell
& "C:\Program Files\MetaTrader 5\terminal64.exe" /config:"C:\Users\Lenovo\.gemini\antigravity\scratch\apex\config\mt5_tester_xauusd.ini"
```
