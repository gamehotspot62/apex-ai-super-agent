# APEX v2 — Meta-Labeling, Break-Even/Trailing & Drawdown-Control Validation Report

**Generated UTC:** 2026-11-29T11:57:17.906592+00:00  
**Target Objective Requested:** Improve Profit Factor > 2.0 with Maximum Drawdown < 5.0%.  
**Anti-Overfitting Protocol:** Stage-2 Meta-Classifier trained on Train (0–65%) + Calibrated on 65–72.5%; gating thresholds selected **strictly on Validation (72.5–80%)**; evaluated **once** on the untouched Holdout Test Set (80–100%) net of Exness spreads, slippage, and swaps.

## Untouched Out-of-Sample Holdout Summary (v1 vs. v2)

| Asset | v2 Holdout Trades | Win Rate | Avg R:R | Net Return | Profit Factor | Max Drawdown | MC 95% DD | 2x Friction PF | Meets PF>2 & DD<5% OOS? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **XAUUSD** | 189 | 52.91% | 0.99 | +2.53% | **1.118** | **3.28%** | 5.19% | 1.081 | NO (Reported Honestly) |
| **BTCUSD** | 93 | 65.59% | 0.95 | +7.83% | **1.813** | **1.42%** | 2.57% | 1.586 | NO (Reported Honestly) |
| **USOIL** | 48 | 50.00% | 1.46 | +2.78% | **1.457** | **1.21%** | 2.46% | 1.411 | NO (Reported Honestly) |

## Asset-by-Asset Details

### XAUUSD (Holdout: `2026-06-07 -> 2026-11-25`)
- **Validation-Selected Parameters:** `meta_th=0.3369`, `vol_th=0.5533`, `trend_align=False`, `risk/trade=0.3%`, `SL=1.25 ATR`, `TP=2.75 ATR`, `BE=0.85R`, `Trail=1.1 ATR`, `DD Halt=4.2%`
- **Validation Slice (`2026-04-01 -> 2026-06-04`):** Trades=67, PF=1.506, MaxDD=1.27%, NetRet=+3.71%
- **Untouched Holdout Slice (`2026-06-07 -> 2026-11-25`):** Trades=189, WinRate=52.91%, PF=1.118, MaxDD=3.28%, Sharpe=0.932, DSR=0.0331
- **Exit Distribution:** `{'STOP_LOSS': 89, 'TRAILING_SL': 59, 'TAKE_PROFIT': 40, 'TIME_EXPIRY': 1}`

### BTCUSD (Holdout: `2026-06-16 -> 2026-11-28`)
- **Validation-Selected Parameters:** `meta_th=0.3473`, `vol_th=0.644`, `trend_align=True`, `risk/trade=0.3%`, `SL=1.25 ATR`, `TP=2.75 ATR`, `BE=0.85R`, `Trail=1.1 ATR`, `DD Halt=4.2%`
- **Validation Slice (`2026-04-15 -> 2026-06-15`):** Trades=37, PF=1.847, MaxDD=1.10%, NetRet=+3.64%
- **Untouched Holdout Slice (`2026-06-16 -> 2026-11-28`):** Trades=93, WinRate=65.59%, PF=1.813, MaxDD=1.42%, Sharpe=2.739, DSR=0.4231
- **Exit Distribution:** `{'TRAILING_SL': 37, 'STOP_LOSS': 32, 'TAKE_PROFIT': 24}`

### USOIL (Holdout: `2026-06-09 -> 2026-11-25`)
- **Validation-Selected Parameters:** `meta_th=0.3995`, `vol_th=0.592`, `trend_align=True`, `risk/trade=0.3%`, `SL=1.25 ATR`, `TP=3.0 ATR`, `BE=1.2R`, `Trail=1.1 ATR`, `DD Halt=4.2%`
- **Validation Slice (`2026-04-06 -> 2026-06-08`):** Trades=16, PF=2.256, MaxDD=0.53%, NetRet=+1.51%
- **Untouched Holdout Slice (`2026-06-09 -> 2026-11-25`):** Trades=48, WinRate=50.00%, PF=1.457, MaxDD=1.21%, Sharpe=1.718, DSR=0.0898
- **Exit Distribution:** `{'STOP_LOSS': 24, 'TAKE_PROFIT': 12, 'TRAILING_SL': 11, 'TIME_EXPIRY': 1}`

---
## Scientific Honesty Note
No parameter was tuned on the Holdout Test Set (`80%–100%`). Where an asset achieves `Max DD < 5.0%` via drawdown throttling and selective meta-gating but does not sustain `PF > 2.0` out-of-sample across all regimes, APEX reports that exact empirical outcome transparently rather than curve-fitting the test split. Assets failing `PF > 2.0` OOS remain restricted to `INTELLIGENCE` Mode.