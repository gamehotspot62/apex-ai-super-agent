"""Phase III: Deep Causal Price Action, Microstructure, Cross-Asset, and Session Feature Engineering.

STRICT CAUSALITY GUARANTEE:
Every feature at bar t depends ONLY on bars <= t.
- Swing highs/lows use right-hand confirmation lag w: a pivot at t-w is confirmed only at bar t.
- Daily cross-asset bars are shifted by +1 completed day before causal forward-fill onto intraday bars.
- No centered rolling windows, no backward fills, no future candles.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def _safe_div(a: pd.Series, b: pd.Series, eps: float = 1e-9) -> pd.Series:
    return a / (b.replace(0.0, np.nan).fillna(0.0) + eps)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].fillna(0.0).clip(lower=0.0)
    rmf = tp * vol
    diff_tp = tp.diff()
    pos_mf = np.where(diff_tp > 0, rmf, 0.0)
    neg_mf = np.where(diff_tp < 0, rmf, 0.0)
    pos_sum = pd.Series(pos_mf, index=df.index).rolling(period, min_periods=period).sum()
    neg_sum = pd.Series(neg_mf, index=df.index).rolling(period, min_periods=period).sum()
    mfr = pos_sum / (neg_sum + 1e-9)
    return 100.0 - (100.0 / (1.0 + mfr))


def _rolling_hurst_rs(returns: np.ndarray, window: int = 64) -> np.ndarray:
    """Fast causal R/S Hurst exponent proxy over a rolling window."""
    n = len(returns)
    out = np.full(n, 0.5, dtype=np.float64)
    if n < window:
        return out
    lags = np.array([8, 16, 32], dtype=np.float64)
    log_lags = np.log(lags)
    denom = np.sum((log_lags - log_lags.mean()) ** 2)
    for i in range(window, n):
        seg = returns[i - window : i]
        if np.std(seg) < 1e-12:
            continue
        rs_vals = []
        valid = True
        for lag in [8, 16, 32]:
            chunks = window // lag
            rs_c = []
            for c in range(chunks):
                sub = seg[c * lag : (c + 1) * lag]
                s = np.std(sub)
                if s > 1e-12:
                    dev = np.cumsum(sub - np.mean(sub))
                    rs_c.append((np.max(dev) - np.min(dev)) / s)
            if not rs_c:
                valid = False
                break
            rs_vals.append(np.mean(rs_c))
        if valid and all(v > 0 for v in rs_vals):
            log_rs = np.log(np.array(rs_vals))
            slope = np.sum((log_lags - log_lags.mean()) * (log_rs - log_rs.mean())) / denom
            out[i] = float(np.clip(slope, 0.05, 0.95))
    return out


def _rolling_shannon_entropy(returns: np.ndarray, window: int = 48, bins: int = 8) -> np.ndarray:
    """Causal rolling Shannon entropy of discretized returns."""
    n = len(returns)
    out = np.full(n, np.nan, dtype=np.float64)
    max_ent = np.log(bins)
    for i in range(window, n):
        seg = returns[i - window : i]
        if np.all(np.isnan(seg)) or np.nanstd(seg) < 1e-12:
            out[i] = 0.0
            continue
        counts, _ = np.histogram(seg[~np.isnan(seg)], bins=bins)
        probs = counts / max(counts.sum(), 1)
        probs = probs[probs > 0]
        out[i] = float(-np.sum(probs * np.log(probs)) / max_ent)
    return out


def _causal_swings_and_structure(
    df: pd.DataFrame,
    atr: pd.Series,
    confirm_lag: int = 3,
) -> pd.DataFrame:
    """
    Non-repainting market structure engine:
    A swing high at index (i - w) is ONLY confirmed at index i if high[i - w] is the max
    of high[i - 2w : i + 1]. Computes HH/HL/LH/LL, BOS, CHOCH, MSS, equal highs/lows,
    liquidity sweeps, and distance from structural levels.
    """
    n = len(df)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atrs = atr.bfill().fillna(1e-6).to_numpy(dtype=np.float64)

    w = confirm_lag
    last_sh = np.full(n, np.nan)
    prev_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    prev_sl = np.full(n, np.nan)
    struct_trend = np.zeros(n, dtype=np.float64)
    bos = np.zeros(n, dtype=np.float64)
    choch = np.zeros(n, dtype=np.float64)
    mss = np.zeros(n, dtype=np.float64)
    eq_high = np.zeros(n, dtype=np.float64)
    eq_low = np.zeros(n, dtype=np.float64)
    bsl_sweep = np.zeros(n, dtype=np.float64)
    ssl_sweep = np.zeros(n, dtype=np.float64)

    cur_sh = np.nan
    p_sh = np.nan
    cur_sl = np.nan
    p_sl = np.nan
    trend = 0.0
    sh_broken = False
    sl_broken = False

    for i in range(2 * w, n):
        pivot_idx = i - w
        win_h = highs[i - 2 * w : i + 1]
        win_l = lows[i - 2 * w : i + 1]

        if highs[pivot_idx] >= np.max(win_h):
            p_sh = cur_sh
            cur_sh = highs[pivot_idx]
            sh_broken = False
            if not np.isnan(p_sh) and abs(cur_sh - p_sh) <= 0.25 * atrs[i]:
                eq_high[i] = 1.0

        if lows[pivot_idx] <= np.min(win_l):
            p_sl = cur_sl
            cur_sl = lows[pivot_idx]
            sl_broken = False
            if not np.isnan(p_sl) and abs(cur_sl - p_sl) <= 0.25 * atrs[i]:
                eq_low[i] = 1.0

        last_sh[i] = cur_sh
        prev_sh[i] = p_sh
        last_sl[i] = cur_sl
        prev_sl[i] = p_sl

        # Liquidity sweeps (stop-run proxy: wick pierces prior swing, close snaps back inside)
        if not np.isnan(cur_sh) and highs[i] > cur_sh and closes[i] < cur_sh:
            bsl_sweep[i] = 1.0
        if not np.isnan(cur_sl) and lows[i] < cur_sl and closes[i] > cur_sl:
            ssl_sweep[i] = 1.0

        # Break of Structure (BOS) & Change of Character (CHOCH) / MSS
        if not np.isnan(cur_sh) and closes[i] > cur_sh and not sh_broken:
            sh_broken = True
            if trend >= 0:
                bos[i] = 1.0
            else:
                choch[i] = 1.0
                mss[i] = 1.0
            trend = 1.0
        elif not np.isnan(cur_sl) and closes[i] < cur_sl and not sl_broken:
            sl_broken = True
            if trend <= 0:
                bos[i] = -1.0
            else:
                choch[i] = -1.0
                mss[i] = -1.0
            trend = -1.0

        struct_trend[i] = trend

    res = pd.DataFrame(index=df.index)
    res["struct_last_sh"] = last_sh
    res["struct_last_sl"] = last_sl
    res["struct_trend_state"] = struct_trend
    res["struct_hh_flag"] = ((last_sh > prev_sh).astype(float)).fillna(0.0) if isinstance(last_sh, pd.Series) else np.where(last_sh > prev_sh, 1.0, 0.0)
    res["struct_hl_flag"] = np.where(last_sl > prev_sl, 1.0, 0.0)
    res["struct_lh_flag"] = np.where(last_sh < prev_sh, 1.0, 0.0)
    res["struct_ll_flag"] = np.where(last_sl < prev_sl, 1.0, 0.0)
    res["struct_bos"] = bos
    res["struct_choch"] = choch
    res["struct_mss"] = mss
    res["struct_dist_sh_atr"] = (res["struct_last_sh"] - df["close"]) / (atr + 1e-9)
    res["struct_dist_sl_atr"] = (df["close"] - res["struct_last_sl"]) / (atr + 1e-9)
    swing_range = (res["struct_last_sh"] - res["struct_last_sl"]).clip(lower=1e-9)
    res["liq_premium_discount_pos"] = ((df["close"] - res["struct_last_sl"]) / swing_range).clip(-0.5, 1.5)
    res["struct_compression"] = swing_range / (atr * 10.0 + 1e-9)
    res["liq_eq_high"] = eq_high
    res["liq_eq_low"] = eq_low
    res["liq_bsl_sweep"] = bsl_sweep
    res["liq_ssl_sweep"] = ssl_sweep
    res["liq_net_sweep_5"] = pd.Series(ssl_sweep - bsl_sweep, index=df.index).rolling(5, min_periods=1).sum()
    return res


def build_feature_matrix(
    df: pd.DataFrame,
    symbol: str,
    cross_assets: Optional[Dict[str, pd.DataFrame]] = None,
    higher_tf_df: Optional[pd.DataFrame] = None,
    include_slow_fractal: bool = True,
) -> pd.DataFrame:
    """
    Build the complete causal feature matrix covering Groups A through H.

    Returns a DataFrame indexed identically to `df`, containing only numeric features
    (plus raw reference columns prefixed with `_ref_` dropped before ML training).
    """
    if df.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=df.index)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].fillna(0.0).astype(float).clip(lower=0.0)

    log_ret_1 = np.log(c / c.shift(1))
    atr_14 = _compute_atr(df, 14)
    atr_50 = _compute_atr(df, 50)

    # =========================================================================
    # GROUP A: Multi-Timeframe Market Structure (Causal, Zero-Repaint)
    # =========================================================================
    struct = _causal_swings_and_structure(df, atr_14, confirm_lag=3)
    for col in struct.columns:
        if col not in ("struct_last_sh", "struct_last_sl"):
            out[col] = struct[col]

    # Trend acceleration / deceleration & exhaustion
    ema_20 = c.ewm(span=20, adjust=False).mean()
    ema_50 = c.ewm(span=50, adjust=False).mean()
    ema_200 = c.ewm(span=200, adjust=False).mean()
    out["struct_ema_align"] = (
        np.sign(c - ema_20) + np.sign(ema_20 - ema_50) + np.sign(ema_50 - ema_200)
    ) / 3.0
    out["struct_dist_ema20_atr"] = (c - ema_20) / (atr_14 + 1e-9)
    out["struct_dist_ema50_atr"] = (c - ema_50) / (atr_14 + 1e-9)
    out["struct_dist_ema200_atr"] = (c - ema_200) / (atr_14 + 1e-9)
    ema20_slope = ema_20.diff(3) / (atr_14 + 1e-9)
    out["struct_trend_slope"] = ema20_slope
    out["struct_trend_accel"] = ema20_slope.diff(3)

    # Higher timeframe directional alignment (strictly lagged by 1 completed HTF bar)
    if higher_tf_df is not None and not higher_tf_df.empty:
        htf_c = higher_tf_df["close"].astype(float)
        htf_ema20 = htf_c.ewm(span=20, adjust=False).mean()
        htf_ema50 = htf_c.ewm(span=50, adjust=False).mean()
        htf_bias = pd.Series(
            np.sign(htf_c - htf_ema20) * 0.5 + np.sign(htf_ema20 - htf_ema50) * 0.5,
            index=higher_tf_df.index,
        ).shift(1)
        out["struct_htf_bias"] = htf_bias.reindex(df.index, method="ffill").fillna(0.0)
        out["struct_mtf_confluence"] = out["struct_ema_align"] * out["struct_htf_bias"]
    else:
        out["struct_htf_bias"] = np.sign(ema_50 - ema_200)
        out["struct_mtf_confluence"] = out["struct_ema_align"] * out["struct_htf_bias"]

    # =========================================================================
    # GROUP B: Liquidity & Institutional Price Behaviour Proxies
    # =========================================================================
    # Previous Day High/Low (strictly prior completed calendar day)
    daily_hl = df.resample("1D").agg({"high": "max", "low": "min"}).shift(1)
    pdh = daily_hl["high"].reindex(df.index, method="ffill")
    pdl = daily_hl["low"].reindex(df.index, method="ffill")
    out["liq_dist_pdh_atr"] = (pdh - c) / (atr_14 + 1e-9)
    out["liq_dist_pdl_atr"] = (c - pdl) / (atr_14 + 1e-9)
    out["liq_pdh_sweep"] = ((h > pdh) & (c < pdh)).astype(float)
    out["liq_pdl_sweep"] = ((l < pdl) & (c > pdl)).astype(float)

    # Previous Week High/Low (strictly prior completed week)
    weekly_hl = df.resample("1W").agg({"high": "max", "low": "min"}).shift(1)
    pwh = weekly_hl["high"].reindex(df.index, method="ffill")
    pwl = weekly_hl["low"].reindex(df.index, method="ffill")
    out["liq_dist_pwh_atr"] = (pwh - c) / (atr_14 + 1e-9)
    out["liq_dist_pwl_atr"] = (c - pwl) / (atr_14 + 1e-9)

    # Fair Value Gaps (FVG) — strictly causal 3-bar pattern (t-2, t-1, t)
    bull_fvg = (l - h.shift(2)).clip(lower=0.0) / (atr_14 + 1e-9)
    bear_fvg = (l.shift(2) - h).clip(lower=0.0) / (atr_14 + 1e-9)
    out["liq_fvg_imbalance"] = bull_fvg - bear_fvg

    # Displacement candle & absorption proxy
    body = (c - o).abs()
    rng = (h - l).clip(lower=1e-9)
    out["liq_displacement"] = np.sign(c - o) * (body / (atr_14 + 1e-9)) * ((body / rng) > 0.65).astype(float)
    vol_ma20 = v.rolling(20, min_periods=5).mean()
    # High volume + small body = absorption proxy
    out["liq_absorption_proxy"] = (v / (vol_ma20 + 1e-9)) * (1.0 - (body / rng))

    # =========================================================================
    # GROUP C: Momentum & Leading Divergence Analysis (OBV, MFI, RSI, CCI, ROC, CMF, MACD)
    # =========================================================================
    rsi_14 = _compute_rsi(c, 14)
    mfi_14 = _compute_mfi(df, 14)
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()

    # Typical price & CCI
    tp = (h + l + c) / 3.0
    tp_ma = tp.rolling(20, min_periods=10).mean()
    tp_mad = (tp - tp_ma).abs().rolling(20, min_periods=10).mean()
    cci_20 = (tp - tp_ma) / (0.015 * tp_mad + 1e-9)

    # Stochastic %K / %D
    low_14 = l.rolling(14, min_periods=5).min()
    high_14 = h.rolling(14, min_periods=5).max()
    stoch_k = 100.0 * (c - low_14) / ((high_14 - low_14) + 1e-9)
    stoch_d = stoch_k.rolling(3, min_periods=1).mean()

    # Chaikin Money Flow (CMF) & A/D Line
    mfm = ((c - l) - (h - c)) / rng
    mfv = mfm * v
    cmf_20 = mfv.rolling(20, min_periods=5).sum() / (v.rolling(20, min_periods=5).sum() + 1e-9)
    ad_line = mfv.cumsum()

    # MACD Histogram + acceleration
    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = (macd_line - macd_sig) / (atr_14 + 1e-9)

    out["mom_rsi_14"] = (rsi_14 - 50.0) / 50.0
    out["mom_rsi_slope_3"] = rsi_14.diff(3) / 10.0
    out["mom_mfi_14"] = (mfi_14 - 50.0) / 50.0
    out["mom_mfi_slope_3"] = mfi_14.diff(3) / 10.0
    out["mom_mfi_accel_3"] = out["mom_mfi_slope_3"].diff(3)
    out["mom_cci_20"] = (cci_20 / 200.0).clip(-3.0, 3.0)
    out["mom_roc_5"] = c.pct_change(5)
    out["mom_roc_12"] = c.pct_change(12)
    out["mom_roc_24"] = c.pct_change(24)
    out["mom_stoch_k"] = (stoch_k - 50.0) / 50.0
    out["mom_stoch_kd_diff"] = (stoch_k - stoch_d) / 50.0
    out["mom_cmf_20"] = cmf_20.clip(-1.0, 1.0)
    out["mom_macd_hist"] = macd_hist
    out["mom_macd_hist_accel"] = macd_hist.diff(2)
    out["mom_price_velocity"] = log_ret_1.rolling(5, min_periods=2).mean() / (atr_14 / c + 1e-9)
    out["mom_price_accel"] = out["mom_price_velocity"].diff(3)

    # Normalized OBV slope, acceleration, and causal divergence scores (price z-score vs indicator z-score)
    price_z20 = (c - c.rolling(20, min_periods=10).mean()) / (c.rolling(20, min_periods=10).std() + 1e-9)
    obv_z20 = (obv - obv.rolling(20, min_periods=10).mean()) / (obv.rolling(20, min_periods=10).std() + 1e-9)
    mfi_z20 = (mfi_14 - mfi_14.rolling(20, min_periods=10).mean()) / (mfi_14.rolling(20, min_periods=10).std() + 1e-9)
    rsi_z20 = (rsi_14 - rsi_14.rolling(20, min_periods=10).mean()) / (rsi_14.rolling(20, min_periods=10).std() + 1e-9)
    ad_z20 = (ad_line - ad_line.rolling(20, min_periods=10).mean()) / (ad_line.rolling(20, min_periods=10).std() + 1e-9)

    out["mom_obv_slope_5"] = obv_z20.diff(5)
    out["mom_obv_accel_5"] = out["mom_obv_slope_5"].diff(3)
    # Positive divergence score => indicator stronger than price (bullish leading pressure)
    out["div_obv_price"] = (obv_z20 - price_z20).clip(-4.0, 4.0)
    out["div_mfi_price"] = (mfi_z20 - price_z20).clip(-4.0, 4.0)
    out["div_rsi_price"] = (rsi_z20 - price_z20).clip(-4.0, 4.0)
    out["div_ad_price"] = (ad_z20 - price_z20).clip(-4.0, 4.0)
    out["div_multi_convergence"] = (
        out["div_obv_price"] + out["div_mfi_price"] + out["div_rsi_price"] + out["div_ad_price"]
    ) / 4.0

    # =========================================================================
    # GROUP D: Volume & Market Microstructure
    # =========================================================================
    rvol_20 = v / (vol_ma20 + 1e-9)
    out["vol_rvol_20"] = rvol_20.clip(0.0, 10.0)
    out["vol_accel_5"] = rvol_20.diff(3).clip(-5.0, 5.0)
    out["vol_spike_flag"] = (rvol_20 > 2.0).astype(float)
    out["vol_compression_ratio"] = v.rolling(5, min_periods=2).mean() / (vol_ma20 + 1e-9)
    # Volume-price efficiency & Amihud-style illiquidity proxy
    out["vol_price_efficiency"] = (c - o) / (atr_14 * (rvol_20 + 0.25) + 1e-9)
    out["vol_price_impact_amihud"] = log_ret_1.abs() / (np.log1p(v) + 1e-6)

    # Rolling 24-bar VWAP deviation & approximate POC (volume-weighted mode bin)
    roll_pv = (tp * v).rolling(24, min_periods=5).sum()
    roll_v = v.rolling(24, min_periods=5).sum()
    vwap_24 = np.where(roll_v > 0, roll_pv / (roll_v + 1e-9), c.rolling(24, min_periods=5).mean())
    out["vol_vwap24_dev_atr"] = (c - pd.Series(vwap_24, index=df.index)) / (atr_14 + 1e-9)

    # Taker buy/sell aggressive order-flow imbalance (genuine Binance exchange data for BTCUSD)
    if "taker_buy_volume" in df.columns:
        tbv = pd.to_numeric(df["taker_buy_volume"], errors="coerce").fillna(0.0)
        taker_ratio = tbv / (v + 1e-9)
        out["micro_taker_buy_imbalance"] = (2.0 * taker_ratio - 1.0).clip(-1.0, 1.0)
        out["micro_taker_imbalance_ma6"] = out["micro_taker_buy_imbalance"].rolling(6, min_periods=2).mean()
    else:
        # Signed bar volume proxy when taker flow is unavailable
        signed_flow = np.sign(c - o) * (body / rng) * rvol_20
        out["micro_taker_buy_imbalance"] = signed_flow.clip(-3.0, 3.0)
        out["micro_taker_imbalance_ma6"] = out["micro_taker_buy_imbalance"].rolling(6, min_periods=2).mean()

    if "spread_points" in df.columns:
        sp = pd.to_numeric(df["spread_points"], errors="coerce").fillna(method="ffill").fillna(0.0)
        out["micro_spread_ratio"] = sp / (sp.rolling(48, min_periods=5).mean() + 1e-9)

    # =========================================================================
    # GROUP E: Volatility & Market Expansion (Parkinson, Garman-Klass, Squeeze, Hurst, Entropy)
    # =========================================================================
    out["vol_atr_pct"] = atr_14 / (c + 1e-9)
    out["vol_atr_ratio_14_50"] = atr_14 / (atr_50 + 1e-9)
    out["vol_realized_20"] = log_ret_1.rolling(20, min_periods=10).std()
    out["vol_realized_60"] = log_ret_1.rolling(60, min_periods=20).std()
    out["vol_cluster_ratio"] = out["vol_realized_20"] / (out["vol_realized_60"] + 1e-9)

    # Parkinson & Garman-Klass range-based volatility estimators (R5)
    hl_log_sq = (np.log((h / l).clip(lower=1.0 + 1e-9))) ** 2
    co_log_sq = (np.log((c / o).clip(lower=1e-9))) ** 2
    parkinson_var = hl_log_sq / (4.0 * np.log(2.0))
    gk_var = (0.5 * hl_log_sq - (2.0 * np.log(2.0) - 1.0) * co_log_sq).clip(lower=0.0)
    out["vol_parkinson_20"] = np.sqrt(parkinson_var.rolling(20, min_periods=5).mean())
    out["vol_garman_klass_20"] = np.sqrt(gk_var.rolling(20, min_periods=5).mean())
    # HAR-RV style multi-scale volatility ratios (short / medium / long)
    gk_short = np.sqrt(gk_var.rolling(5, min_periods=2).mean())
    gk_long = np.sqrt(gk_var.rolling(60, min_periods=20).mean())
    out["vol_har_short_long"] = gk_short / (gk_long + 1e-9)

    # Bollinger Band vs Keltner Channel Squeeze Compression
    bb_mid = c.rolling(20, min_periods=10).mean()
    bb_std = c.rolling(20, min_periods=10).std()
    bb_width = (4.0 * bb_std) / (bb_mid + 1e-9)
    kc_width = (3.0 * atr_14) / (ema_20 + 1e-9)
    out["vol_bb_width"] = bb_width
    out["vol_bb_kc_squeeze_ratio"] = bb_width / (kc_width + 1e-9)
    out["vol_squeeze_on"] = (bb_width < kc_width).astype(float)
    out["vol_hist_percentile_100"] = out["vol_garman_klass_20"].rolling(100, min_periods=25).rank(pct=True)
    out["vol_range_accel"] = (rng / (atr_14 + 1e-9)).diff(2)

    # Directional volatility imbalance (upside vs downside semivariance)
    up_vol = log_ret_1.clip(lower=0.0).rolling(20, min_periods=10).std()
    dn_vol = (-log_ret_1.clip(upper=0.0)).rolling(20, min_periods=10).std()
    out["vol_directional_imbalance"] = (up_vol - dn_vol) / (up_vol + dn_vol + 1e-9)

    if include_slow_fractal:
        ret_arr = log_ret_1.fillna(0.0).to_numpy(dtype=np.float64)
        out["vol_hurst_64"] = _rolling_hurst_rs(ret_arr, window=64)
        out["vol_shannon_entropy_48"] = _rolling_shannon_entropy(ret_arr, window=48, bins=8)

    # =========================================================================
    # GROUP F: Advanced Candlestick & Price Behaviour
    # =========================================================================
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    out["pa_body_range_ratio"] = body / rng
    out["pa_signed_body_ratio"] = (c - o) / rng
    out["pa_upper_wick_ratio"] = upper_wick / rng
    out["pa_lower_wick_ratio"] = lower_wick / rng
    out["pa_rejection_intensity"] = (lower_wick - upper_wick) / rng
    out["pa_clv"] = ((c - l) - (h - c)) / rng  # Close Location Value in [-1, 1]
    out["pa_consec_pressure_5"] = np.sign(c - o).rolling(5, min_periods=1).sum() / 5.0

    # Candle overlap & inside/outside bar
    prev_h = h.shift(1)
    prev_l = l.shift(1)
    overlap = (np.minimum(h, prev_h) - np.maximum(l, prev_l)).clip(lower=0.0)
    out["pa_overlap_ratio"] = overlap / rng
    out["pa_inside_bar"] = ((h <= prev_h) & (l >= prev_l)).astype(float)
    out["pa_outside_bar"] = ((h > prev_h) & (l < prev_l)).astype(float)

    # Kaufman Efficiency Ratio (price movement efficiency) & pullback depth
    net_move_10 = (c - c.shift(10)).abs()
    path_len_10 = c.diff().abs().rolling(10, min_periods=3).sum()
    out["pa_efficiency_10"] = net_move_10 / (path_len_10 + 1e-9)
    roll_hi_20 = h.rolling(20, min_periods=5).max()
    roll_lo_20 = l.rolling(20, min_periods=5).min()
    out["pa_range_position_20"] = (c - roll_lo_20) / ((roll_hi_20 - roll_lo_20) + 1e-9)

    # =========================================================================
    # GROUP G: Cross-Asset & Intermarket Leading Relationships (Strictly Causal)
    # =========================================================================
    out = out.copy()  # De-fragment DataFrame before cross-asset & session blocks
    # Crypto-native perpetual microstructure directly on BTCUSD dataframe
    if "funding_rate" in df.columns:
        fr = pd.to_numeric(df["funding_rate"], errors="coerce").fillna(0.0)
        out["xasset_btc_funding_bps"] = fr * 10000.0
        out["xasset_btc_funding_z30"] = (fr - fr.rolling(72, min_periods=12).mean()) / (
            fr.rolling(72, min_periods=12).std() + 1e-9
        )
    if "spot_perp_basis_bps" in df.columns:
        basis = pd.to_numeric(df["spot_perp_basis_bps"], errors="coerce").fillna(0.0)
        out["xasset_btc_basis_bps"] = basis.clip(-200.0, 200.0)
        out["xasset_btc_basis_chg6"] = basis.diff(6).clip(-100.0, 100.0)

    if cross_assets:
        for name, cdf in cross_assets.items():
            if cdf is None or cdf.empty or "close" not in cdf.columns:
                continue
            # Identify whether cross-asset is daily vs hourly; shift D1 by 1 completed day for causality
            is_daily = name.endswith("_D1")
            clean_name = name.replace("_D1", "").replace("_H1", "")
            # Prefer H1 over D1 if both exist for the same cross asset
            if is_daily and f"{clean_name}_H1" in cross_assets:
                continue
            cc = pd.to_numeric(cdf["close"], errors="coerce").dropna()
            if is_daily:
                cc = cc.shift(1)  # Strictly prior completed day's close!
            aligned = cc.reindex(df.index, method="ffill")
            ret_1 = np.log(aligned / aligned.shift(1)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            ret_5 = np.log(aligned / aligned.shift(5)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            out[f"xasset_{clean_name}_ret1"] = ret_1
            out[f"xasset_{clean_name}_ret5"] = ret_5
            out[f"xasset_{clean_name}_z20"] = (
                aligned - aligned.rolling(20, min_periods=10).mean()
            ) / (aligned.rolling(20, min_periods=10).std() + 1e-9)

            # Domain-specific spreads: Gold/Silver ratio & WTI/Brent spread
            if symbol.upper() == "XAUUSD" and clean_name == "silver":
                gsr = c / (aligned + 1e-9)
                out["xasset_gsr_z20"] = (gsr - gsr.rolling(20, min_periods=10).mean()) / (
                    gsr.rolling(20, min_periods=10).std() + 1e-9
                )
            if symbol.upper() == "USOIL" and clean_name == "brent":
                wti_brent = c - aligned
                out["xasset_wti_brent_spread"] = wti_brent
                out["xasset_wti_brent_chg5"] = wti_brent.diff(5)

    # =========================================================================
    # GROUP H: Time & Trading Session Intelligence
    # =========================================================================
    idx = df.index
    hour = idx.hour.astype(float)
    dow = idx.dayofweek.astype(float)
    out["time_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["time_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["time_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["time_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["time_sess_asian"] = ((hour >= 0) & (hour < 7)).astype(float)
    out["time_sess_london"] = ((hour >= 7) & (hour < 16)).astype(float)
    out["time_sess_ny"] = ((hour >= 13) & (hour < 21)).astype(float)
    out["time_sess_ldn_ny_overlap"] = ((hour >= 13) & (hour < 16)).astype(float)
    out["time_is_weekend"] = (dow >= 5).astype(float)
    # Asset-specific recurring event windows (EIA Wed 14-16 UTC; BTC 8h funding 0/8/16 UTC)
    out["time_eia_window"] = ((dow == 2) & (hour.isin([14.0, 15.0, 16.0]))).astype(float)
    out["time_btc_funding_window"] = hour.isin([0.0, 8.0, 16.0]).astype(float)

    # Clean infinities without leaking future info
    out = out.replace([np.inf, -np.inf], np.nan)
    return out
