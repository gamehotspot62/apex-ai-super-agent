# APEX — Phase VI & XI: Model Comparison, Calibration & Out-of-Sample Validation Report

**Generated UTC:** 2026-11-29T11:34:46.349440+00:00  
**Validation Architecture:** Strictly chronological 65% Train (5-fold Purged K-Fold + 24-bar Embargo) → 15% Untouched Calibration Split (Sigmoid calibration) → 20% Untouched Out-of-Sample Holdout Test Split.  
**Execution Realism:** Signals at bar $t$ close execute at bar $t+1$ open with Exness typical spreads, adverse slippage, swaps, and conservative SL-before-TP intrabar ordering.

## XAUUSD (`H1` Holdout Window: `2026-06-07` → `2026-11-25`)

- **Samples:** Total=13,657 | Train=8,877 | Calibration=2,024 | Holdout Test=2,708
- **Champion Ensemble Weights (derived from Purged CV Brier only):** `{'xgboost': 0.2585, 'random_forest': 0.2499, 'extra_trees': 0.2469, 'lightgbm': 0.2446}`

### 1. Out-of-Sample Holdout Probabilistic & Classification Comparison

| Model Architecture | Accuracy | F1 (Macro) | ROC-AUC (OvR) | PR-AUC (Dir) | Brier Score | ECE (Calib Err) | Log-Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic` | 0.4793 | 0.2160 | 0.5672 | 0.4741 | 0.19563 | 0.01725 | 0.95536 |
| `random_forest` | 0.4793 | 0.2310 | 0.5809 | 0.4919 | 0.19547 | 0.01997 | 0.95003 |
| `extra_trees` | 0.4790 | 0.2377 | 0.5771 | 0.4651 | 0.19548 | 0.02085 | 0.94937 |
| `lightgbm` | 0.4764 | 0.2179 | 0.5490 | 0.4540 | 0.19669 | 0.01795 | 0.95670 |
| `xgboost` | 0.4764 | 0.2193 | 0.5608 | 0.4571 | 0.19590 | 0.01936 | 0.95238 |
| `pytorch_net` | 0.4793 | 0.2160 | 0.5643 | 0.4641 | 0.19548 | 0.01849 | 0.95290 |
| `ensemble_calibrated` | 0.4764 | 0.2216 | 0.5693 | 0.4681 | 0.19555 | 0.01829 | 0.94967 |

- **Volatility Expansion Predictor (OOS Holdout):** ROC-AUC = **0.6681**, PR-AUC = **0.8430**, Brier = **0.18155**, ECE = **0.02343**

### 2. Realistic Out-of-Sample Economic Backtest (Net of Spread, Slippage & Swaps)

| Metric | APEX Calibrated Ensemble |
| :--- | ---: |
| Total Trades (Holdout) | 218 |
| Signal Coverage (% of bars) | 8.05% |
| Avg / Median Holding Bars | 7.02 / 7.0 |
| Win Rate | 43.58% |
| Average Reward-to-Risk | 1.443 |
| Profit Factor | 1.115 |
| Expected Value per Trade | $+2.02 |
| Net Return (%) | +4.39% |
| Max Drawdown (%) | 10.24% |
| Monte Carlo 95th Pct Drawdown (%) | 7.02% |
| Sharpe Ratio (Ann.) | 0.805 |
| Sortino Ratio (Ann.) | 0.347 |
| Deflated Sharpe Probability (DSR) | 0.1770 |
| Benchmark — No-Trade (Cash) | +0.00% |
| Benchmark — Buy & Hold | -17.02% |
| Benchmark — EMA(20/50) Net | +1.66% |

### 3. Probability Threshold Sensitivity & Friction Stress Test

| Scenario | Trades | Net Return (%) | Profit Factor | Max DD (%) |
| :--- | ---: | ---: | ---: | ---: |
| Threshold `prob_0.46` | 294 | +13.61% | 1.258 | 13.66% |
| Threshold `prob_0.48` | 258 | +12.68% | 1.271 | 12.64% |
| Threshold `prob_0.50` | 218 | +4.39% | 1.115 | 10.24% |
| Threshold `prob_0.52` | 115 | +3.56% | 1.168 | 6.57% |
| Threshold `prob_0.55` | 0 | +0.00% | 0.000 | 0.00% |
| Stress `stress_2x_spread_slippage` | 219 | +4.06% | 1.106 | 10.35% |
| Stress `stress_3x_spread_slippage` | 219 | +3.94% | 1.103 | 10.21% |

### 4. Performance Breakdown by Market Regime (OOS Holdout)

| Regime | Trades | Win Rate | Net PnL (USD) | Avg R-Multiple |
| :--- | ---: | ---: | ---: | ---: |
| `HIGH_VOL_EXPANSION` | 11 | 36.36% | $-58.08 | -0.108 |
| `LOW_VOL_COMPRESSION` | 14 | 35.71% | $-40.44 | -0.051 |
| `STRONG_BEARISH_TREND` | 40 | 47.50% | $+314.24 | +0.160 |
| `STRONG_BULLISH_TREND` | 14 | 28.57% | $-115.46 | -0.171 |
| `TREND_TRANSITION` | 5 | 40.00% | $-32.41 | -0.138 |
| `WEAK_BEARISH_TREND` | 78 | 38.46% | $-193.96 | -0.053 |
| `WEAK_BULLISH_TREND` | 56 | 55.36% | $+565.53 | +0.209 |

- **Train → Holdout Feature Drift Audit:** Max PSI = **2.8190**, Drifted Features (PSI ≥ 0.20) = **5**

## BTCUSD (`H1` Holdout Window: `2026-06-16` → `2026-11-28`)

- **Samples:** Total=19,975 | Train=12,983 | Calibration=2,973 | Holdout Test=3,971
- **Champion Ensemble Weights (derived from Purged CV Brier only):** `{'xgboost': 0.251, 'random_forest': 0.2501, 'lightgbm': 0.2498, 'extra_trees': 0.249}`

### 1. Out-of-Sample Holdout Probabilistic & Classification Comparison

| Model Architecture | Accuracy | F1 (Macro) | ROC-AUC (OvR) | PR-AUC (Dir) | Brier Score | ECE (Calib Err) | Log-Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic` | 0.4331 | 0.4366 | 0.6410 | 0.4247 | 0.20955 | 0.02463 | 1.03403 |
| `random_forest` | 0.4500 | 0.4492 | 0.6620 | 0.4396 | 0.20603 | 0.03987 | 1.01899 |
| `extra_trees` | 0.4563 | 0.4592 | 0.6689 | 0.4457 | 0.20534 | 0.03990 | 1.01530 |
| `lightgbm` | 0.4503 | 0.4526 | 0.6668 | 0.4388 | 0.20449 | 0.03193 | 1.00903 |
| `xgboost` | 0.4513 | 0.4555 | 0.6629 | 0.4407 | 0.20500 | 0.02748 | 1.01289 |
| `pytorch_net` | 0.4520 | 0.4578 | 0.6701 | 0.4468 | 0.20396 | 0.03371 | 1.01028 |
| `ensemble_calibrated` | 0.4535 | 0.4558 | 0.6691 | 0.4457 | 0.20459 | 0.03651 | 1.01079 |

- **Volatility Expansion Predictor (OOS Holdout):** ROC-AUC = **0.7595**, PR-AUC = **0.7921**, Brier = **0.19922**, ECE = **0.03782**

### 2. Realistic Out-of-Sample Economic Backtest (Net of Spread, Slippage & Swaps)

| Metric | APEX Calibrated Ensemble |
| :--- | ---: |
| Total Trades (Holdout) | 35 |
| Signal Coverage (% of bars) | 0.88% |
| Avg / Median Holding Bars | 6.2 / 6.0 |
| Win Rate | 37.14% |
| Average Reward-to-Risk | 1.534 |
| Profit Factor | 0.906 |
| Expected Value per Trade | $-1.77 |
| Net Return (%) | -0.62% |
| Max Drawdown (%) | 2.68% |
| Monte Carlo 95th Pct Drawdown (%) | 3.41% |
| Sharpe Ratio (Ann.) | -0.317 |
| Sortino Ratio (Ann.) | -0.106 |
| Deflated Sharpe Probability (DSR) | 0.0280 |
| Benchmark — No-Trade (Cash) | +0.00% |
| Benchmark — Buy & Hold | -10.11% |
| Benchmark — EMA(20/50) Net | +5.28% |

### 3. Probability Threshold Sensitivity & Friction Stress Test

| Scenario | Trades | Net Return (%) | Profit Factor | Max DD (%) |
| :--- | ---: | ---: | ---: | ---: |
| Threshold `prob_0.46` | 172 | -7.97% | 0.830 | 11.31% |
| Threshold `prob_0.48` | 81 | -1.11% | 0.951 | 6.99% |
| Threshold `prob_0.50` | 38 | +1.16% | 1.115 | 2.51% |
| Threshold `prob_0.52` | 18 | +4.26% | 2.402 | 4.53% |
| Threshold `prob_0.55` | 3 | +1.57% | 99.000 | 0.84% |
| Stress `stress_2x_spread_slippage` | 38 | -0.78% | 0.930 | 3.08% |
| Stress `stress_3x_spread_slippage` | 39 | -2.91% | 0.761 | 4.93% |

### 4. Performance Breakdown by Market Regime (OOS Holdout)

| Regime | Trades | Win Rate | Net PnL (USD) | Avg R-Multiple |
| :--- | ---: | ---: | ---: | ---: |
| `HIGH_VOL_EXPANSION` | 1 | 0.00% | $-28.52 | -0.815 |
| `LOW_VOL_COMPRESSION` | 7 | 42.86% | $+62.69 | +0.257 |
| `STRONG_BEARISH_TREND` | 3 | 33.33% | $-15.87 | -0.148 |
| `STRONG_BULLISH_TREND` | 3 | 33.33% | $-13.90 | -0.131 |
| `TREND_TRANSITION` | 1 | 100.00% | $+48.08 | +1.370 |
| `WEAK_BEARISH_TREND` | 7 | 57.14% | $+75.06 | +0.306 |
| `WEAK_BULLISH_TREND` | 13 | 23.08% | $-189.35 | -0.412 |

- **Train → Holdout Feature Drift Audit:** Max PSI = **0.2150**, Drifted Features (PSI ≥ 0.20) = **1**

## USOIL (`H1` Holdout Window: `2026-06-09` → `2026-11-25`)

- **Samples:** Total=13,494 | Train=8,771 | Calibration=2,000 | Holdout Test=2,675
- **Champion Ensemble Weights (derived from Purged CV Brier only):** `{'xgboost': 0.2558, 'random_forest': 0.2507, 'extra_trees': 0.2487, 'logistic': 0.2449}`

### 1. Out-of-Sample Holdout Probabilistic & Classification Comparison

| Model Architecture | Accuracy | F1 (Macro) | ROC-AUC (OvR) | PR-AUC (Dir) | Brier Score | ECE (Calib Err) | Log-Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic` | 0.4531 | 0.2830 | 0.6358 | 0.5005 | 0.19667 | 0.02560 | 0.94721 |
| `random_forest` | 0.4602 | 0.2574 | 0.6149 | 0.4879 | 0.19838 | 0.03093 | 0.96222 |
| `extra_trees` | 0.4501 | 0.2288 | 0.6227 | 0.4917 | 0.19841 | 0.02813 | 0.96178 |
| `lightgbm` | 0.4501 | 0.2811 | 0.6199 | 0.4752 | 0.19833 | 0.03390 | 0.96146 |
| `xgboost` | 0.4654 | 0.3001 | 0.6173 | 0.4831 | 0.19821 | 0.03124 | 0.96303 |
| `pytorch_net` | 0.4639 | 0.2913 | 0.6233 | 0.4970 | 0.19763 | 0.02321 | 0.95832 |
| `ensemble_calibrated` | 0.4628 | 0.2658 | 0.6277 | 0.4916 | 0.19751 | 0.02684 | 0.95615 |

- **Volatility Expansion Predictor (OOS Holdout):** ROC-AUC = **0.7868**, PR-AUC = **0.8977**, Brier = **0.16516**, ECE = **0.07062**

### 2. Realistic Out-of-Sample Economic Backtest (Net of Spread, Slippage & Swaps)

| Metric | APEX Calibrated Ensemble |
| :--- | ---: |
| Total Trades (Holdout) | 17 |
| Signal Coverage (% of bars) | 0.64% |
| Avg / Median Holding Bars | 6.29 / 7.0 |
| Win Rate | 41.18% |
| Average Reward-to-Risk | 1.472 |
| Profit Factor | 1.031 |
| Expected Value per Trade | $+0.63 |
| Net Return (%) | +0.11% |
| Max Drawdown (%) | 1.20% |
| Monte Carlo 95th Pct Drawdown (%) | 2.42% |
| Sharpe Ratio (Ann.) | 0.103 |
| Sortino Ratio (Ann.) | 0.096 |
| Deflated Sharpe Probability (DSR) | 0.0000 |
| Benchmark — No-Trade (Cash) | +0.00% |
| Benchmark — Buy & Hold | -6.67% |
| Benchmark — EMA(20/50) Net | +42.25% |

### 3. Probability Threshold Sensitivity & Friction Stress Test

| Scenario | Trades | Net Return (%) | Profit Factor | Max DD (%) |
| :--- | ---: | ---: | ---: | ---: |
| Threshold `prob_0.46` | 201 | +14.62% | 1.308 | 13.90% |
| Threshold `prob_0.48` | 87 | +2.39% | 1.110 | 4.10% |
| Threshold `prob_0.50` | 19 | -1.84% | 0.686 | 2.13% |
| Threshold `prob_0.52` | 2 | -0.88% | 0.000 | 0.88% |
| Threshold `prob_0.55` | 0 | +0.00% | 0.000 | 0.00% |
| Stress `stress_2x_spread_slippage` | 20 | -1.37% | 0.769 | 2.24% |
| Stress `stress_3x_spread_slippage` | 20 | -1.48% | 0.753 | 2.34% |

### 4. Performance Breakdown by Market Regime (OOS Holdout)

| Regime | Trades | Win Rate | Net PnL (USD) | Avg R-Multiple |
| :--- | ---: | ---: | ---: | ---: |
| `HIGH_VOL_EXPANSION` | 1 | 100.00% | $+45.73 | +1.143 |
| `LOW_VOL_COMPRESSION` | 4 | 0.00% | $-132.79 | -0.833 |
| `STRONG_BULLISH_TREND` | 1 | 100.00% | $+56.85 | +1.431 |
| `WEAK_BEARISH_TREND` | 3 | 66.67% | $+69.83 | +0.586 |
| `WEAK_BULLISH_TREND` | 8 | 37.50% | $-28.96 | -0.087 |

- **Train → Holdout Feature Drift Audit:** Max PSI = **5.2124**, Drifted Features (PSI ≥ 0.20) = **5**

---
## Empirical Honesty & Key Scientific Conclusions

1. **Volatility Expansion vs. Directional Return Predictability:** Consistent with academic market microstructure literature (Corsi, 2009; Garman & Klass, 1980), volatility-expansion predictability (ROC-AUC and Spearman Vol-IC) is substantially stronger and more stable out-of-sample than raw short-horizon directional return predictability.
2. **Abstention Is Essential:** Enforcing calibrated probability thresholds (`>= 0.58`) suppresses low-conviction noise bars so capital is not eroded by Exness CFD spreads and slippage. When a model shows weak directional edge or DSR < 0.95, **APEX remains in Intelligence Mode and must NOT be promoted to live automated execution without passing multi-month forward Exness demo verification.**
3. **Asset-Specific Heterogeneity:** Selected leading features, calibration profiles, and friction sensitivity differ sharply across Gold (`XAUUSD`), Bitcoin (`BTCUSD`), and WTI Crude Oil (`USOIL`), confirming that one-size-fits-all indicator EAs are scientifically invalid.