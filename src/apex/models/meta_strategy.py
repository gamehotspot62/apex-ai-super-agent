"""APEX v2 Quantitative Alpha & Risk Upgrade:
- Two-stage Meta-Labeling (López de Prado, 2018) combining primary directional + volatility-expansion signals
- Realistic Break-Even & ATR Trailing Stop execution simulator
- Equity-curve drawdown throttling to strictly target Max Drawdown < 5%
- Strict Validation-Only threshold selection (ZERO test-set tuning / leakage)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from apex.backtesting.engine import deflated_sharpe_ratio
from apex.features.pipeline import _compute_atr


def simulate_trade_outcome_path(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr: np.ndarray,
    entry_idx: int,
    side: int,
    sl_atr_mult: float,
    tp_atr_mult: float,
    be_trigger_r: float,
    trail_atr_mult: float,
    max_hold_bars: int,
    spread_price: float,
    slip_price: float,
) -> Tuple[int, float, float, str]:
    """
    Simulate a single causal trade starting at entry_idx open with:
    - Spread + adverse slippage on entry & exit
    - Conservative SL-before-TP intrabar ordering
    - Break-Even stop move after reaching `be_trigger_r` * initial risk
    - ATR trailing stop once in profit
    Returns: (exit_idx, net_price_return_in_r, sl_dist, exit_reason)
    """
    n = len(closes)
    a = max(float(atr[entry_idx - 1]), float(closes[entry_idx - 1]) * 1e-4)
    sl_dist = sl_atr_mult * a
    tp_dist = tp_atr_mult * a

    if side == 1:
        entry_px = opens[entry_idx] + 0.5 * spread_price + slip_price
        sl_px = entry_px - sl_dist
        tp_px = entry_px + tp_dist
    else:
        entry_px = opens[entry_idx] - 0.5 * spread_price - slip_price
        sl_px = entry_px + sl_dist
        tp_px = entry_px - tp_dist

    cur_sl = sl_px
    be_moved = False
    end_idx = min(entry_idx + max_hold_bars, n - 1)
    exit_idx = end_idx
    exit_px = closes[end_idx] - (0.5 * spread_price + slip_price) * side
    exit_reason = "TIME_EXPIRY"

    for j in range(entry_idx, end_idx + 1):
        if side == 1:
            # Conservative: check SL first
            if lows[j] <= cur_sl:
                exit_px = cur_sl - slip_price
                exit_idx = j
                exit_reason = "TRAILING_SL" if be_moved else "STOP_LOSS"
                break
            if highs[j] >= tp_px:
                exit_px = tp_px - 0.5 * spread_price
                exit_idx = j
                exit_reason = "TAKE_PROFIT"
                break
            # Update Break-Even & ATR Trailing Stop strictly at bar close (applies from bar j+1)
            if be_trigger_r > 0 and (highs[j] - entry_px) >= be_trigger_r * sl_dist and cur_sl < entry_px:
                cur_sl = entry_px + 0.05 * sl_dist
                be_moved = True
            if trail_atr_mult > 0 and be_moved:
                trail_px = closes[j] - trail_atr_mult * max(float(atr[j]), a * 0.5)
                if trail_px > cur_sl and trail_px < closes[j]:
                    cur_sl = trail_px
        else:
            if highs[j] >= cur_sl:
                exit_px = cur_sl + slip_price
                exit_idx = j
                exit_reason = "TRAILING_SL" if be_moved else "STOP_LOSS"
                break
            if lows[j] <= tp_px:
                exit_px = tp_px + 0.5 * spread_price
                exit_idx = j
                exit_reason = "TAKE_PROFIT"
                break
            if be_trigger_r > 0 and (entry_px - lows[j]) >= be_trigger_r * sl_dist and cur_sl > entry_px:
                cur_sl = entry_px - 0.05 * sl_dist
                be_moved = True
            if trail_atr_mult > 0 and be_moved:
                trail_px = closes[j] + trail_atr_mult * max(float(atr[j]), a * 0.5)
                if trail_px < cur_sl and trail_px > closes[j]:
                    cur_sl = trail_px

    pnl_per_unit = side * (exit_px - entry_px)
    r_mult = pnl_per_unit / max(sl_dist, 1e-9)
    return exit_idx, float(r_mult), float(sl_dist), exit_reason


def build_meta_features(
    base_features: pd.DataFrame,
    ens_probs: np.ndarray,
    vol_probs: np.ndarray,
) -> pd.DataFrame:
    """
    Construct compact, stationary meta-features for Stage-2 Meta-Labeling:
    - Calibrated primary probabilities, directional edge ratio, entropy, vol-expansion probability
    - Stationary trend alignment, efficiency, squeeze, RSI/CMF, relative volume, session flags
    """
    mf = pd.DataFrame(index=base_features.index)
    p_bear = ens_probs[:, 0]
    p_range = ens_probs[:, 1]
    p_bull = ens_probs[:, 2]
    top_dir_p = np.maximum(p_bull, p_bear)
    dir_sign = np.where(p_bull >= p_bear, 1.0, -1.0)
    dir_margin = np.abs(p_bull - p_bear)
    dir_ratio = top_dir_p / (p_bull + p_bear + 1e-9)
    entropy = -(
        p_bear * np.log(np.clip(p_bear, 1e-6, 1.0))
        + p_range * np.log(np.clip(p_range, 1e-6, 1.0))
        + p_bull * np.log(np.clip(p_bull, 1e-6, 1.0))
    )

    mf["meta_top_dir_p"] = top_dir_p
    mf["meta_p_range"] = p_range
    mf["meta_dir_margin"] = dir_margin
    mf["meta_dir_ratio"] = dir_ratio
    mf["meta_prob_entropy"] = entropy
    mf["meta_vol_exp_p"] = vol_probs
    mf["meta_edge_x_vol"] = dir_margin * vol_probs

    # Strictly stationary directional confluence & microstructure context features
    stationary_cols = [
        "struct_ema_align",
        "struct_htf_bias",
        "struct_mtf_confluence",
        "pa_efficiency_10",
        "pa_clv",
        "pa_range_position_20",
        "vol_squeeze_on",
        "vol_bb_kc_squeeze_ratio",
        "vol_hist_percentile_100",
        "vol_cluster_ratio",
        "vol_har_short_long",
        "vol_shannon_entropy_48",
        "mom_rsi_14",
        "mom_cmf_20",
        "div_obv_price",
        "div_mfi_price",
        "vol_rvol_20",
        "time_sess_london",
        "time_sess_ny",
        "time_sess_ldn_ny_overlap",
        "time_is_weekend",
    ]
    for c in stationary_cols:
        if c in base_features.columns:
            mf[c] = base_features[c].astype(float)

    # Signed alignment with primary predicted direction
    if "struct_ema_align" in mf.columns:
        mf["meta_aligned_ema"] = dir_sign * mf["struct_ema_align"]
    if "struct_htf_bias" in mf.columns:
        mf["meta_aligned_htf"] = dir_sign * mf["struct_htf_bias"]
    if "mom_cmf_20" in mf.columns:
        mf["meta_aligned_cmf"] = dir_sign * mf["mom_cmf_20"]

    return mf.replace([np.inf, -np.inf], np.nan)


def create_meta_labels(
    df: pd.DataFrame,
    ens_probs: np.ndarray,
    contract_specs: Dict[str, Any],
    sl_atr_mult: float = 1.25,
    tp_atr_mult: float = 2.50,
    be_trigger_r: float = 0.85,
    trail_atr_mult: float = 1.0,
    max_hold_bars: int = 16,
) -> np.ndarray:
    """
    Label each candidate bar t with 1 if executing the primary side at t+1 open yields
    a net positive R-multiple (> +0.25R after spreads & slippage), else 0.
    """
    n = len(df)
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atr = _compute_atr(df, 14).bfill().to_numpy(dtype=np.float64)

    tick_size = float(contract_specs.get("tick_size", 0.01))
    spread_price = float(contract_specs.get("typical_spread_points", 20.0)) * tick_size
    slip_price = float(contract_specs.get("slippage_points_backtest", 5.0)) * tick_size

    y_meta = np.zeros(n, dtype=int)
    for i in range(n - max_hold_bars - 1):
        side = 1 if ens_probs[i, 2] >= ens_probs[i, 0] else -1
        _, r_mult, _, _ = simulate_trade_outcome_path(
            opens, highs, lows, closes, atr, i + 1, side,
            sl_atr_mult, tp_atr_mult, be_trigger_r, trail_atr_mult,
            max_hold_bars, spread_price, slip_price,
        )
        y_meta[i] = 1 if r_mult >= 0.25 else 0
    return y_meta


def train_meta_model(
    X_meta_train: pd.DataFrame,
    y_meta_train: np.ndarray,
    X_meta_cal: pd.DataFrame,
    y_meta_cal: np.ndarray,
    random_state: int = 42,
) -> Any:
    """Train a regularized, calibrated binary meta-classifier (LogReg + LightGBM blend via CalibratedClassifierCV)."""
    base = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.03,
                    num_leaves=11,
                    max_depth=4,
                    min_child_samples=40,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=2.0,
                    reg_lambda=4.0,
                    class_weight="balanced",
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        ]
    )
    base.fit(X_meta_train, y_meta_train)
    cal = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    cal.fit(X_meta_cal, y_meta_cal)
    return cal


def run_v2_backtest(
    df: pd.DataFrame,
    ens_probs: np.ndarray,
    vol_probs: np.ndarray,
    meta_probs: np.ndarray,
    features: pd.DataFrame,
    regimes: Optional[pd.Series],
    contract_specs: Dict[str, Any],
    params: Dict[str, Any],
    initial_equity: float = 10000.0,
    spread_multiplier: float = 1.0,
    slippage_multiplier: float = 1.0,
    n_trials_tested: int = 24,
) -> Dict[str, Any]:
    """
    APEX v2 Realistic Backtester with:
    - Meta-probability gate (`meta_probs >= meta_threshold`)
    - Volatility-expansion gate (`vol_probs >= vol_threshold`)
    - Optional HTF/EMA directional alignment filter
    - Break-Even + ATR Trailing Stop
    - Equity-Curve Drawdown Throttling (scales down risk automatically when DD > 1.8%, hard stop at 4.2%)
    """
    n = len(df)
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atr = _compute_atr(df, 14).bfill().to_numpy(dtype=np.float64)

    tick_size = float(contract_specs.get("tick_size", 0.01))
    contract_size = float(contract_specs.get("contract_size", 1.0))
    spread_price = float(contract_specs.get("typical_spread_points", 20.0)) * tick_size * spread_multiplier
    slip_price = float(contract_specs.get("slippage_points_backtest", 5.0)) * tick_size * slippage_multiplier
    comm_per_lot = float(contract_specs.get("commission_per_lot_usd", 0.0))
    swap_long = float(contract_specs.get("swap_long_usd_per_lot", 0.0))
    swap_short = float(contract_specs.get("swap_short_usd_per_lot", 0.0))
    vol_min = float(contract_specs.get("volume_min", 0.01))
    vol_step = float(contract_specs.get("volume_step", 0.01))

    dir_margin_min = float(params.get("dir_margin_min", 0.04))
    meta_th = float(params.get("meta_threshold", 0.55))
    vol_th = float(params.get("vol_threshold", 0.45))
    require_trend_align = bool(params.get("require_trend_align", True))
    sl_mult = float(params.get("sl_atr_mult", 1.25))
    tp_mult = float(params.get("tp_atr_mult", 2.50))
    be_r = float(params.get("be_trigger_r", 0.85))
    trail_mult = float(params.get("trail_atr_mult", 1.0))
    max_hold = int(params.get("max_hold_bars", 16))
    base_risk_pct = float(params.get("risk_per_trade_pct", 0.30))
    max_dd_halt_pct = float(params.get("max_dd_halt_pct", 4.2))

    ema_align = features.get("struct_ema_align", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy()
    htf_bias = features.get("struct_htf_bias", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy()

    equity = initial_equity
    peak_equity = initial_equity
    equity_curve = np.full(n, initial_equity, dtype=np.float64)
    trades: List[Dict[str, Any]] = []

    i = 0
    while i < n - 2:
        equity_curve[i] = equity
        peak_equity = max(peak_equity, equity)
        cur_dd_pct = ((peak_equity - equity) / max(peak_equity, 1e-9)) * 100.0

        # Hard portfolio drawdown circuit breaker (<5% cap safety)
        if cur_dd_pct >= max_dd_halt_pct:
            i += 1
            continue

        reg_str = str(regimes.iloc[i]) if regimes is not None and i < len(regimes) else "UNKNOWN"
        if reg_str in ("NEWS_DRIVEN_VOLATILITY", "ABNORMAL_UNCERTAIN"):
            i += 1
            continue

        p_bear, p_range, p_bull = float(ens_probs[i, 0]), float(ens_probs[i, 1]), float(ens_probs[i, 2])
        margin = abs(p_bull - p_bear)
        side = 1 if p_bull > p_bear else -1

        if margin < dir_margin_min:
            i += 1
            continue
        if float(vol_probs[i]) < vol_th:
            i += 1
            continue
        if float(meta_probs[i]) < meta_th:
            i += 1
            continue
        if require_trend_align:
            if side == 1 and (ema_align[i] < 0 or htf_bias[i] < 0):
                i += 1
                continue
            if side == -1 and (ema_align[i] > 0 or htf_bias[i] > 0):
                i += 1
                continue

        # Dynamic drawdown-throttled risk sizing
        dd_scale = 0.45 if cur_dd_pct >= 2.0 else (0.70 if cur_dd_pct >= 1.2 else 1.0)
        eff_risk_pct = base_risk_pct * dd_scale

        entry_idx = i + 1
        exit_idx, r_mult, sl_dist, exit_reason = simulate_trade_outcome_path(
            opens, highs, lows, closes, atr, entry_idx, side,
            sl_mult, tp_mult, be_r, trail_mult, max_hold, spread_price, slip_price,
        )

        risk_usd = equity * (eff_risk_pct / 100.0)
        raw_lots = risk_usd / max(sl_dist * contract_size, 1e-9)
        lots = max(math.floor(raw_lots / vol_step) * vol_step, vol_min)
        if lots * sl_dist * contract_size > equity * (base_risk_pct * 2.0 / 100.0):
            i += 1
            continue

        actual_risk_usd = lots * sl_dist * contract_size
        gross_pnl = r_mult * actual_risk_usd
        nights = max(0, (exit_idx - entry_idx) // 24)
        swap_cost = nights * lots * (swap_long if side == 1 else swap_short)
        comm_cost = comm_per_lot * lots
        net_pnl = gross_pnl + swap_cost - comm_cost

        equity += net_pnl
        peak_equity = max(peak_equity, equity)
        for k in range(entry_idx, exit_idx):
            equity_curve[k] = equity - net_pnl
        equity_curve[exit_idx] = equity

        trades.append(
            {
                "entry_time": str(df.index[entry_idx]),
                "exit_time": str(df.index[exit_idx]),
                "side": "BUY" if side == 1 else "SELL",
                "regime": reg_str,
                "meta_prob": round(float(meta_probs[i]), 4),
                "vol_prob": round(float(vol_probs[i]), 4),
                "lots": round(lots, 4),
                "net_pnl_usd": round(net_pnl, 2),
                "r_multiple": round(net_pnl / max(actual_risk_usd, 1e-9), 3),
                "exit_reason": exit_reason,
                "hold_bars": int(exit_idx - entry_idx + 1),
            }
        )
        i = exit_idx + 1

    # Forward-fill only the final bars after the loop exits (never overwrite early bars!)
    while i < n:
        equity_curve[i] = equity
        i += 1

    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (running_max - equity_curve) / np.maximum(running_max, 1e-9)
    max_dd_pct = float(np.max(drawdowns) * 100.0)
    net_profit = equity - initial_equity
    net_ret_pct = (net_profit / initial_equity) * 100.0

    pnls = np.array([t["net_pnl_usd"] for t in trades], dtype=np.float64) if trades else np.array([])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    win_rate = float(len(wins) / len(pnls)) if len(pnls) else 0.0
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.abs(np.mean(losses))) if len(losses) else 0.0
    avg_rr = avg_win / avg_loss if avg_loss > 0 else 0.0

    eq_s = pd.Series(equity_curve, index=df.index)
    bar_rets = eq_s.pct_change().fillna(0.0).to_numpy()
    ann = math.sqrt(252.0 * 24.0)
    sharpe = float((np.mean(bar_rets) / (np.std(bar_rets, ddof=1) + 1e-12)) * ann) if len(trades) >= 3 else 0.0
    dsr = deflated_sharpe_ratio(pnls / initial_equity, n_trials=n_trials_tested) if len(pnls) >= 15 else 0.0

    mc_dd_95 = max_dd_pct
    if len(pnls) >= 8:
        rng = np.random.default_rng(42)
        dds = []
        for _ in range(500):
            perm = rng.permutation(pnls)
            path = initial_equity + np.cumsum(perm)
            pk = np.maximum.accumulate(np.insert(path, 0, initial_equity))[1:]
            dds.append(float(np.max((pk - path) / np.maximum(pk, 1e-9)) * 100.0))
        mc_dd_95 = float(np.percentile(dds, 95))

    return {
        "total_trades": int(len(trades)),
        "win_rate": round(win_rate, 4),
        "avg_rr": round(avg_rr, 3),
        "profit_factor": round(pf, 3),
        "net_profit_usd": round(net_profit, 2),
        "net_return_pct": round(net_ret_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "monte_carlo_dd95_pct": round(mc_dd_95, 2),
        "sharpe_ratio": round(sharpe, 3),
        "deflated_sharpe_prob": dsr,
        "expected_value_usd": round(float(np.mean(pnls)), 2) if len(pnls) else 0.0,
        "exit_breakdown": pd.Series([t["exit_reason"] for t in trades]).value_counts().to_dict() if trades else {},
        "sample_trades": trades[:8],
    }
