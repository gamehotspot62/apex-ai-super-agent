# APEX — Phase IV & V: Leading Predictive Variable Discovery & Asset Feature Rankings

**Generated UTC:** 2026-11-29T11:30:50.021210+00:00  
**Data Provenance:** 100% real historical exchange datasets (COMEX `GC=F`, Binance `BTCUSDT` Spot+Perp+Funding, NYMEX `CL=F`, plus Yahoo Finance cross-assets).  
**Statistical Rigor:** Chronological 65%/35% discovery/out-of-sample split, Benjamini–Hochberg FDR correction ($\alpha = 0.05$), block-bootstrap 95% CIs, Granger predictability tests, and Spearman correlation redundancy pruning ($|\rho| < 0.80$).

> **Scientific Integrity Note:** Statistical predictability (non-zero IC or Granger significance) does **not** prove economic causality and does **not** guarantee profitable trading after broker spreads and slippage. All weak or unstable features are reported honestly alongside statistically significant findings.

## XAUUSD (`H1` Primary Horizon = 12 Bars)

- **Evaluated Bars:** 13,657 (Discovery Train: 8,877 | Untouched OOS: 4,780)
- **Candidate Features Tested:** 121
- **Statistically Significant Directional Features (FDR q < 0.05 & Sign-Stable OOS):** 31
- **Statistically Significant Volatility-Expansion Features (FDR q < 0.05 & Sign-Stable OOS):** 28
- **Compact Selected Leading Feature Set (18 features):** `vol_realized_20, vol_realized_60, vol_bb_width, vol_garman_klass_20, vol_cluster_ratio, mom_cmf_20, mom_macd_hist, vol_shannon_entropy_48, time_dow_cos, xasset_vix_z20, liq_dist_pdl_atr, xasset_gsr_z20, xasset_silver_z20, mom_cci_20, struct_trend_state, vol_bb_kc_squeeze_ratio, xasset_us10y_ret5, vol_hist_percentile_100`

### Top Ranked Candidate Features (Out-of-Sample Evidence)

| Rank | Feature | OOS Dir IC | FDR q (Dir) | OOS Vol IC | FDR q (Vol) | Granger p | Best Horizon (bars) | Med Lead (bars) | OOS Dir Acc | Stable | Selected |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | `vol_realized_20` | +0.0821 | 0.0000 | +0.1747 | 0.0000 | 1.0000 | 24 | 6.0 | 49.31% | Yes | YES |
| 2 | `vol_realized_60` | +0.0797 | 0.0000 | +0.1523 | 0.0000 | 1.0000 | 24 | 6.0 | 50.26% | Yes | YES |
| 3 | `vol_bb_width` | +0.0941 | 0.0000 | +0.1358 | 0.0000 | 1.0000 | 24 | 5.0 | 53.35% | Yes | YES |
| 4 | `vol_garman_klass_20` | +0.0781 | 0.0000 | +0.1910 | 0.0000 | 1.0000 | 24 | 6.0 | 48.13% | No | YES |
| 5 | `vol_parkinson_20` | +0.0830 | 0.0000 | +0.1915 | 0.0000 | 1.0000 | 24 | 6.0 | 47.86% | No | No |
| 6 | `vol_atr_pct` | +0.0713 | 0.0000 | +0.1708 | 0.0000 | 1.0000 | 24 | 6.0 | 49.48% | No | No |
| 7 | `vol_cluster_ratio` | +0.0396 | 0.0219 | +0.0766 | 0.0000 | 1.0000 | 24 | 5.0 | 51.46% | Yes | YES |
| 8 | `mom_cmf_20` | +0.0563 | 0.0009 | -0.0580 | 0.0006 | 1.0000 | 12 | 5.0 | 52.21% | Yes | YES |
| 9 | `mom_macd_hist` | +0.0859 | 0.0000 | -0.0016 | 0.9636 | 1.0000 | 12 | 5.0 | 54.59% | Yes | YES |
| 10 | `vol_shannon_entropy_48` | -0.0719 | 0.0000 | -0.0364 | 0.0462 | 1.0000 | 24 | 5.0 | 53.73% | Yes | YES |
| 11 | `time_dow_cos` | +0.0289 | 0.1069 | -0.0927 | 0.0000 | 1.0000 | 24 | 5.0 | 50.01% | Yes | YES |
| 12 | `xasset_vix_z20` | +0.0599 | 0.0003 | +0.0372 | 0.0405 | 1.0000 | 24 | 5.0 | 54.34% | Yes | YES |
| 13 | `liq_dist_pdl_atr` | +0.0433 | 0.0136 | +0.0457 | 0.0109 | 1.0000 | 12 | 5.0 | 54.37% | Yes | YES |
| 14 | `xasset_gsr_z20` | -0.0558 | 0.0010 | +0.0445 | 0.0121 | 1.0000 | 12 | 5.0 | 52.72% | Yes | YES |
| 15 | `xasset_silver_z20` | +0.0543 | 0.0013 | -0.0359 | 0.0495 | 1.0000 | 12 | 5.0 | 53.35% | Yes | YES |
| 16 | `mom_cci_20` | +0.0679 | 0.0000 | -0.0010 | 0.9636 | 1.0000 | 12 | 5.0 | 54.55% | Yes | YES |
| 17 | `mom_roc_12` | +0.0648 | 0.0001 | -0.0065 | 0.7880 | 1.0000 | 12 | 5.0 | 53.23% | Yes | No |
| 18 | `struct_trend_state` | +0.0241 | 0.1952 | -0.0663 | 0.0001 | 1.0000 | 3 | 5.0 | 49.71% | Yes | YES |

### XAUUSD Trained Model Feature Importance Ranking (Tree Ensemble Normalized MDI)

| Feature | Normalized Importance |
| :--- | ---: |
| `vol_garman_klass_20` | 0.1467 |
| `xasset_us10y_ret5` | 0.1026 |
| `mom_cmf_20` | 0.0918 |
| `vol_realized_60` | 0.0744 |
| `liq_dist_pdl_atr` | 0.0718 |
| `vol_bb_kc_squeeze_ratio` | 0.0663 |
| `vol_hist_percentile_100` | 0.0563 |
| `vol_shannon_entropy_48` | 0.0551 |
| `vol_cluster_ratio` | 0.0473 |
| `vol_bb_width` | 0.0455 |
| `vol_realized_20` | 0.0425 |
| `mom_macd_hist` | 0.0409 |
| `xasset_vix_z20` | 0.0383 |
| `time_dow_cos` | 0.0312 |
| `xasset_gsr_z20` | 0.0306 |

## BTCUSD (`H1` Primary Horizon = 12 Bars)

- **Evaluated Bars:** 19,975 (Discovery Train: 12,983 | Untouched OOS: 6,992)
- **Candidate Features Tested:** 118
- **Statistically Significant Directional Features (FDR q < 0.05 & Sign-Stable OOS):** 9
- **Statistically Significant Volatility-Expansion Features (FDR q < 0.05 & Sign-Stable OOS):** 38
- **Compact Selected Leading Feature Set (18 features):** `time_is_weekend, vol_garman_klass_20, time_dow_sin, vol_bb_width, vol_cluster_ratio, vol_realized_60, vol_har_short_long, vol_atr_ratio_14_50, vol_price_impact_amihud, xasset_vix_z20, liq_dist_pwl_atr, time_dow_cos, vol_compression_ratio, vol_rvol_20, vol_shannon_entropy_48, liq_dist_pdl_atr, time_hour_sin, pa_clv`

### Top Ranked Candidate Features (Out-of-Sample Evidence)

| Rank | Feature | OOS Dir IC | FDR q (Dir) | OOS Vol IC | FDR q (Vol) | Granger p | Best Horizon (bars) | Med Lead (bars) | OOS Dir Acc | Stable | Selected |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | `time_is_weekend` | +0.0589 | 0.0000 | -0.1855 | 0.0000 | 1.0000 | 24 | 5.0 | 52.83% | Yes | YES |
| 2 | `vol_garman_klass_20` | -0.0007 | 0.9795 | +0.2314 | 0.0000 | 1.0000 | 24 | 5.0 | 48.40% | No | YES |
| 3 | `vol_parkinson_20` | -0.0009 | 0.9795 | +0.2303 | 0.0000 | 1.0000 | 24 | 5.0 | 48.21% | No | No |
| 4 | `vol_atr_pct` | -0.0054 | 0.9164 | +0.2395 | 0.0000 | 1.0000 | 24 | 5.0 | 49.12% | No | No |
| 5 | `vol_realized_20` | +0.0010 | 0.9795 | +0.2129 | 0.0000 | 1.0000 | 24 | 5.0 | 48.62% | Yes | No |
| 6 | `time_dow_sin` | -0.0430 | 0.0052 | +0.1764 | 0.0000 | 1.0000 | 24 | 5.0 | 46.17% | No | YES |
| 7 | `vol_bb_width` | -0.0264 | 0.1507 | +0.1765 | 0.0000 | 1.0000 | 24 | 5.0 | 46.00% | No | YES |
| 8 | `vol_cluster_ratio` | -0.0368 | 0.0221 | +0.1376 | 0.0000 | 1.0000 | 24 | 5.0 | 53.17% | Yes | YES |
| 9 | `vol_realized_60` | +0.0057 | 0.9148 | +0.1429 | 0.0000 | 1.0000 | 6 | 5.0 | 51.85% | Yes | YES |
| 10 | `vol_har_short_long` | -0.0047 | 0.9453 | +0.1599 | 0.0000 | 1.0000 | 24 | 6.0 | 45.11% | No | YES |
| 11 | `vol_atr_ratio_14_50` | -0.0171 | 0.3937 | +0.1424 | 0.0000 | 1.0000 | 24 | 6.0 | 46.21% | No | YES |
| 12 | `vol_hist_percentile_100` | -0.0079 | 0.7712 | +0.1414 | 0.0000 | 1.0000 | 24 | 6.0 | 47.92% | No | No |
| 13 | `vol_price_impact_amihud` | +0.0097 | 0.7354 | +0.1382 | 0.0000 | 1.0000 | 1 | 5.0 | 49.58% | Yes | YES |
| 14 | `xasset_vix_z20` | +0.0680 | 0.0000 | -0.0406 | 0.0024 | 1.0000 | 24 | 5.0 | 52.97% | Yes | YES |
| 15 | `liq_dist_pwl_atr` | +0.0154 | 0.4519 | -0.0859 | 0.0000 | 1.0000 | 24 | 6.0 | 50.09% | No | YES |
| 16 | `time_dow_cos` | +0.0365 | 0.0221 | +0.0497 | 0.0002 | 1.0000 | 12 | 5.0 | 50.23% | Yes | YES |
| 17 | `vol_compression_ratio` | +0.0427 | 0.0052 | +0.0431 | 0.0012 | 1.0000 | 12 | 6.0 | 49.85% | Yes | YES |
| 18 | `vol_rvol_20` | +0.0219 | 0.2753 | +0.0755 | 0.0000 | 1.0000 | 6 | 5.0 | 49.69% | Yes | YES |

### BTCUSD Trained Model Feature Importance Ranking (Tree Ensemble Normalized MDI)

| Feature | Normalized Importance |
| :--- | ---: |
| `time_dow_sin` | 0.1464 |
| `vol_realized_60` | 0.0868 |
| `xasset_vix_z20` | 0.0763 |
| `time_dow_cos` | 0.0686 |
| `liq_dist_pwl_atr` | 0.0673 |
| `time_hour_sin` | 0.0647 |
| `vol_atr_ratio_14_50` | 0.0637 |
| `vol_garman_klass_20` | 0.0609 |
| `vol_shannon_entropy_48` | 0.0582 |
| `liq_dist_pdl_atr` | 0.0519 |
| `vol_rvol_20` | 0.0483 |
| `vol_har_short_long` | 0.0440 |
| `vol_bb_width` | 0.0438 |
| `vol_cluster_ratio` | 0.0427 |
| `vol_compression_ratio` | 0.0351 |

## USOIL (`H1` Primary Horizon = 12 Bars)

- **Evaluated Bars:** 13,494 (Discovery Train: 8,771 | Untouched OOS: 4,723)
- **Candidate Features Tested:** 122
- **Statistically Significant Directional Features (FDR q < 0.05 & Sign-Stable OOS):** 2
- **Statistically Significant Volatility-Expansion Features (FDR q < 0.05 & Sign-Stable OOS):** 36
- **Compact Selected Leading Feature Set (18 features):** `vol_parkinson_20, vol_realized_60, time_dow_cos, xasset_wti_brent_spread, vol_cluster_ratio, vol_bb_width, time_hour_sin, vol_shannon_entropy_48, vol_har_short_long, vol_rvol_20, vol_directional_imbalance, vol_spike_flag, mom_roc_12, time_sess_ny, vol_accel_5, struct_hl_flag, time_sess_asian, struct_dist_sl_atr`

### Top Ranked Candidate Features (Out-of-Sample Evidence)

| Rank | Feature | OOS Dir IC | FDR q (Dir) | OOS Vol IC | FDR q (Vol) | Granger p | Best Horizon (bars) | Med Lead (bars) | OOS Dir Acc | Stable | Selected |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | `vol_parkinson_20` | -0.0102 | 0.7054 | +0.2347 | 0.0000 | 1.0000 | 12 | 5.0 | 47.84% | Yes | YES |
| 2 | `vol_realized_60` | +0.0096 | 0.7054 | +0.2287 | 0.0000 | 1.0000 | 24 | 5.0 | 47.64% | No | YES |
| 3 | `vol_garman_klass_20` | -0.0096 | 0.7054 | +0.2404 | 0.0000 | 1.0000 | 1 | 5.0 | 51.38% | No | No |
| 4 | `vol_atr_pct` | -0.0220 | 0.3486 | +0.2228 | 0.0000 | 1.0000 | 24 | 5.0 | 51.40% | No | No |
| 5 | `vol_realized_20` | -0.0233 | 0.3266 | +0.1851 | 0.0000 | 1.0000 | 12 | 5.0 | 48.16% | Yes | No |
| 6 | `time_dow_cos` | -0.0968 | 0.0000 | -0.0571 | 0.0006 | 1.0000 | 12 | 5.0 | 53.85% | Yes | YES |
| 7 | `xasset_wti_brent_spread` | -0.0375 | 0.0558 | +0.0776 | 0.0000 | 1.0000 | 24 | 5.0 | 54.20% | Yes | YES |
| 8 | `vol_cluster_ratio` | -0.0875 | 0.0000 | -0.0174 | 0.4332 | 1.0000 | 24 | 5.0 | 54.05% | Yes | YES |
| 9 | `vol_bb_width` | -0.0339 | 0.0927 | +0.0991 | 0.0000 | 1.0000 | 6 | 5.0 | 49.34% | Yes | YES |
| 10 | `time_hour_sin` | +0.0277 | 0.2034 | +0.1249 | 0.0000 | 1.0000 | 12 | 5.0 | 47.54% | No | YES |
| 11 | `vol_compression_ratio` | +0.0094 | 0.7054 | -0.1139 | 0.0000 | 1.0000 | 3 | 6.0 | 51.11% | Yes | No |
| 12 | `vol_shannon_entropy_48` | -0.0391 | 0.0558 | -0.0426 | 0.0137 | 1.0000 | 24 | 5.0 | 51.02% | Yes | YES |
| 13 | `vol_har_short_long` | -0.0229 | 0.3339 | -0.0705 | 0.0000 | 1.0000 | 24 | 6.0 | 50.77% | Yes | YES |
| 14 | `vol_bb_kc_squeeze_ratio` | -0.0372 | 0.0558 | -0.0423 | 0.0144 | 1.0000 | 6 | 5.0 | 50.05% | Yes | No |
| 15 | `vol_rvol_20` | +0.0344 | 0.0923 | -0.0451 | 0.0085 | 1.0000 | 3 | 6.0 | 51.89% | Yes | YES |
| 16 | `vol_directional_imbalance` | -0.0280 | 0.1995 | -0.0394 | 0.0250 | 1.0000 | 12 | 5.0 | 52.42% | Yes | YES |
| 17 | `liq_absorption_proxy` | +0.0342 | 0.0923 | -0.0374 | 0.0341 | 1.0000 | 3 | 5.0 | 53.27% | Yes | No |
| 18 | `vol_spike_flag` | +0.0211 | 0.3746 | -0.0679 | 0.0000 | 1.0000 | 1 | 5.0 | 49.48% | Yes | YES |

### USOIL Trained Model Feature Importance Ranking (Tree Ensemble Normalized MDI)

| Feature | Normalized Importance |
| :--- | ---: |
| `time_hour_sin` | 0.1820 |
| `vol_parkinson_20` | 0.0906 |
| `vol_accel_5` | 0.0788 |
| `vol_realized_60` | 0.0762 |
| `time_sess_ny` | 0.0688 |
| `xasset_wti_brent_spread` | 0.0678 |
| `vol_directional_imbalance` | 0.0607 |
| `vol_bb_width` | 0.0599 |
| `vol_cluster_ratio` | 0.0592 |
| `vol_shannon_entropy_48` | 0.0544 |
| `vol_har_short_long` | 0.0488 |
| `vol_rvol_20` | 0.0473 |
| `struct_dist_sl_atr` | 0.0412 |
| `mom_roc_12` | 0.0268 |
| `time_dow_cos` | 0.0178 |
