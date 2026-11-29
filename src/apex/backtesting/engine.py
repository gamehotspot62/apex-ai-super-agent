"""Phase XI: Scientific Backtesting, Walk-Forward Validation, Stress Testing & Deflated Sharpe Ratio.

Incorporates realistic Exness trading frictions:
- Broker spread (in points * tick_size)
- Adverse slippage (entry + exit)
- Commissions per lot
- Overnight swap accrual
- Next-bar open execution (zero same-bar close lookahead!)
- Compares AI predictions against Buy-and-Hold, Simple Trend Baseline, and No-Trade Benchmark
- Computes Deflated Sharpe Ratio (Bailey & López de Prado, 2014) and Monte Carlo drawdown distributions
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math

import numpy as np
import pandas as pd
from scipy import stats

from apex.features.pipeline import _compute_atr


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int = 12, periods_per_year: float = 252.0) -> float:
    """
    Bailey & López de Prado (2014) Deflated Sharpe Ratio (probability in [0, 1] that
    the true Sharpe ratio exceeds zero after adjusting for selection bias & non-normality).
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20 or np.std(r) < 1e-12:
        return 0.0
    sr_non_ann = float(np.mean(r) / np.std(r, ddof=1))
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # Pearson kurtosis (normal = 3)

    # Expected maximum Sharpe under null across n_trials independent backtests
    euler_gamma = 0.5772156649
    if n_trials <= 1:
        sr_star = 0.0
    else:
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(n - 1, 1))

    denom_sq = max(1.0 - skew * sr_non_ann + ((kurt - 1.0) / 4.0) * (sr_non_ann ** 2), 1e-9)
    z_stat = ((sr_non_ann - sr_star) * math.sqrt(max(n - 1, 1))) / math.sqrt(denom_sq)
    return round(float(stats.norm.cdf(z_stat)), 4)


def run_realistic_backtest(
    df: pd.DataFrame,
    probs: np.ndarray,
    regimes: Optional[pd.Series],
    contract_specs: Dict[str, Any],
    prob_threshold: float = 0.58,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.25,
    max_hold_bars: int = 12,
    risk_per_trade_pct: float = 0.50,
    initial_equity: float = 10000.0,
    spread_multiplier: float = 1.0,
    slippage_multiplier: float = 1.0,
    n_trials_tested: int = 12,
) -> Dict[str, Any]:
    """
    Strictly causal bar-by-bar event backtester on out-of-sample period.
    Signals generated at bar i close are executed at bar i+1 open with spread + slippage.
    """
    n = len(df)
    if n < 30 or len(probs) != n:
        return {"error": "Insufficient bars for backtesting", "total_trades": 0}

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

    equity = initial_equity
    equity_curve = np.full(n, initial_equity, dtype=np.float64)
    trades: List[Dict[str, Any]] = []
    signal_bars = 0
    false_alarms = 0

    i = 0
    while i < n - 2:
        equity_curve[i] = equity
        p_bear, p_range, p_bull = float(probs[i, 0]), float(probs[i, 1]), float(probs[i, 2])
        reg_str = str(regimes.iloc[i]) if regimes is not None and i < len(regimes) else "UNKNOWN"

        # Respect untradable regimes
        if reg_str in ("NEWS_DRIVEN_VOLATILITY", "ABNORMAL_UNCERTAIN"):
            i += 1
            continue

        side = 0
        if p_bull >= prob_threshold and p_bull > p_bear:
            side = 1
        elif p_bear >= prob_threshold and p_bear > p_bull:
            side = -1

        if side == 0:
            i += 1
            continue

        signal_bars += 1
        # Execute on NEXT bar open (zero lookahead!)
        entry_idx = i + 1
        a = max(atr[i], closes[i] * 1e-4)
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

        risk_usd = equity * (risk_per_trade_pct / 100.0)
        raw_lots = risk_usd / max(sl_dist * contract_size, 1e-9)
        lots = max(math.floor(raw_lots / vol_step) * vol_step, vol_min)
        # Enforce hard cap so min_lot never exceeds 2x risk budget
        if lots * sl_dist * contract_size > equity * (risk_per_trade_pct * 2.0 / 100.0):
            i += 1
            continue

        exit_idx = min(entry_idx + max_hold_bars, n - 1)
        exit_px = closes[exit_idx]
        exit_reason = "TIME_EXPIRY"
        lead_bars = exit_idx - entry_idx

        for j in range(entry_idx, min(entry_idx + max_hold_bars + 1, n)):
            equity_curve[j] = equity
            if side == 1:
                # Conservative: check SL before TP if both touched in same bar
                if lows[j] <= sl_px:
                    exit_px = sl_px - slip_price
                    exit_idx = j
                    exit_reason = "STOP_LOSS"
                    lead_bars = j - entry_idx + 1
                    break
                if highs[j] >= tp_px:
                    exit_px = tp_px - 0.5 * spread_price
                    exit_idx = j
                    exit_reason = "TAKE_PROFIT"
                    lead_bars = j - entry_idx + 1
                    break
            else:
                if highs[j] >= sl_px:
                    exit_px = sl_px + slip_price
                    exit_idx = j
                    exit_reason = "STOP_LOSS"
                    lead_bars = j - entry_idx + 1
                    break
                if lows[j] <= tp_px:
                    exit_px = tp_px + 0.5 * spread_price
                    exit_idx = j
                    exit_reason = "TAKE_PROFIT"
                    lead_bars = j - entry_idx + 1
                    break

        if exit_reason == "TIME_EXPIRY":
            exit_px = closes[exit_idx] - (0.5 * spread_price + slip_price) * side

        gross_pnl = side * (exit_px - entry_px) * lots * contract_size
        nights = max(0, (exit_idx - entry_idx) // 24)
        swap_cost = nights * lots * (swap_long if side == 1 else swap_short)
        comm_cost = comm_per_lot * lots
        net_pnl = gross_pnl + swap_cost - comm_cost

        equity += net_pnl
        equity_curve[exit_idx] = equity
        if net_pnl < 0:
            false_alarms += 1

        trades.append(
            {
                "entry_time": str(df.index[entry_idx]),
                "exit_time": str(df.index[exit_idx]),
                "side": "BUY" if side == 1 else "SELL",
                "regime": reg_str,
                "prob": round(p_bull if side == 1 else p_bear, 4),
                "lots": round(lots, 4),
                "gross_pnl_usd": round(gross_pnl, 2),
                "net_pnl_usd": round(net_pnl, 2),
                "r_multiple": round(net_pnl / max(risk_usd, 1e-9), 3),
                "exit_reason": exit_reason,
                "hold_bars": int(lead_bars),
            }
        )
        i = exit_idx + 1

    # Forward-fill only the final bars after the loop exits (never overwrite pre-trade bars!)
    while i < n:
        equity_curve[i] = equity
        i += 1

    # Compute comprehensive quantitative metrics
    eq_series = pd.Series(equity_curve, index=df.index)
    bar_rets = eq_series.pct_change().fillna(0.0).to_numpy()
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (running_max - equity_curve) / np.maximum(running_max, 1e-9)
    max_dd_pct = float(np.max(drawdowns) * 100.0)
    net_profit = equity - initial_equity
    net_return_pct = (net_profit / initial_equity) * 100.0

    pnls = np.array([t["net_pnl_usd"] for t in trades], dtype=np.float64) if trades else np.array([])
    r_mults = np.array([t["r_multiple"] for t in trades], dtype=np.float64) if trades else np.array([])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    profit_factor = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    win_rate = float(len(wins) / len(pnls)) if len(pnls) else 0.0
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.abs(np.mean(losses))) if len(losses) else 0.0
    avg_rr = avg_win / avg_loss if avg_loss > 0 else 0.0
    ev_per_trade = float(np.mean(pnls)) if len(pnls) else 0.0
    recovery_factor = net_return_pct / max(max_dd_pct, 1e-6) if max_dd_pct > 0 else 0.0

    # Annualized Sharpe & Sortino (assuming H1 ~ 6000 bars/yr for commodities, 8760 for BTC; use conservative 252*24)
    ann_factor = math.sqrt(252.0 * 24.0)
    sharpe = float((np.mean(bar_rets) / (np.std(bar_rets, ddof=1) + 1e-12)) * ann_factor) if len(trades) >= 3 else 0.0
    downside = bar_rets[bar_rets < 0]
    down_std = float(np.std(downside, ddof=1)) if len(downside) > 2 else 1e-9
    sortino = float((np.mean(bar_rets) / (down_std + 1e-12)) * ann_factor) if len(trades) >= 3 else 0.0
    dsr = deflated_sharpe_ratio(pnls / initial_equity, n_trials=n_trials_tested) if len(pnls) >= 20 else 0.0

    # Monte Carlo trade-sequence bootstrap (500 shuffles) for realistic drawdown uncertainty
    mc_dd_95 = max_dd_pct
    if len(pnls) >= 10:
        rng = np.random.default_rng(42)
        dds = []
        for _ in range(500):
            perm = rng.permutation(pnls)
            path = initial_equity + np.cumsum(perm)
            pk = np.maximum.accumulate(np.insert(path, 0, initial_equity))[1:]
            dds.append(float(np.max((pk - path) / np.maximum(pk, 1e-9)) * 100.0))
        mc_dd_95 = float(np.percentile(dds, 95))

    # Regime breakdown
    regime_stats: Dict[str, Dict[str, Any]] = {}
    if trades:
        tdf = pd.DataFrame(trades)
        for reg_name, grp in tdf.groupby("regime"):
            regime_stats[str(reg_name)] = {
                "trades": int(len(grp)),
                "win_rate": round(float((grp["net_pnl_usd"] > 0).mean()), 4),
                "net_pnl_usd": round(float(grp["net_pnl_usd"].sum()), 2),
                "avg_r": round(float(grp["r_multiple"].mean()), 3),
            }

    # Benchmarks on identical holdout period: Buy & Hold and Simple EMA(20/50) Crossover
    bh_ret_pct = ((closes[-1] / closes[0]) - 1.0) * 100.0
    ema20 = pd.Series(closes).ewm(span=20, adjust=False).mean().to_numpy()
    ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().to_numpy()
    pos_sma = np.where(ema20 > ema50, 1.0, -1.0)
    bar_px_ret = np.diff(closes) / closes[:-1]
    cost_bps = (spread_price + 2 * slip_price) / np.mean(closes)
    turns = np.abs(np.diff(pos_sma))
    sma_rets = pos_sma[:-1] * bar_px_ret - 0.5 * turns * cost_bps
    sma_ret_pct = float((np.prod(1.0 + sma_rets) - 1.0) * 100.0)

    return {
        "total_bars": int(n),
        "total_trades": int(len(trades)),
        "signal_coverage_pct": round((signal_bars / max(n, 1)) * 100.0, 2),
        "false_alarm_rate": round(false_alarms / max(len(trades), 1), 4) if trades else 0.0,
        "avg_hold_bars": round(float(np.mean([t["hold_bars"] for t in trades])), 2) if trades else 0.0,
        "median_hold_bars": round(float(np.median([t["hold_bars"] for t in trades])), 2) if trades else 0.0,
        "initial_equity_usd": initial_equity,
        "final_equity_usd": round(equity, 2),
        "net_profit_usd": round(net_profit, 2),
        "net_return_pct": round(net_return_pct, 2),
        "profit_factor": round(profit_factor, 3) if math.isfinite(profit_factor) else 99.0,
        "win_rate": round(win_rate, 4),
        "avg_rr": round(avg_rr, 3),
        "expected_value_usd": round(ev_per_trade, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "deflated_sharpe_prob": dsr,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "monte_carlo_dd95_pct": round(mc_dd_95, 2),
        "recovery_factor": round(recovery_factor, 3),
        "benchmarks": {
            "no_trade_return_pct": 0.0,
            "buy_and_hold_return_pct": round(float(bh_ret_pct), 2),
            "simple_ema20_50_net_return_pct": round(sma_ret_pct, 2),
        },
        "regime_breakdown": regime_stats,
        "sample_trades": trades[:10],
    }


def run_stress_and_sensitivity_suite(
    df: pd.DataFrame,
    probs: np.ndarray,
    regimes: Optional[pd.Series],
    contract_specs: Dict[str, Any],
    base_threshold: float = 0.58,
) -> Dict[str, Any]:
    """Run parameter sensitivity across probability thresholds and 2x/3x friction stress tests."""
    sensitivity = {}
    for th in [0.46, 0.48, 0.50, 0.52, 0.55]:
        bt = run_realistic_backtest(df, probs, regimes, contract_specs, prob_threshold=th)
        sensitivity[f"prob_{th:.2f}"] = {
            "trades": bt.get("total_trades", 0),
            "net_return_pct": bt.get("net_return_pct", 0.0),
            "profit_factor": bt.get("profit_factor", 0.0),
            "win_rate": bt.get("win_rate", 0.0),
            "max_dd_pct": bt.get("max_drawdown_pct", 0.0),
        }

    stress_2x = run_realistic_backtest(
        df, probs, regimes, contract_specs, prob_threshold=base_threshold, spread_multiplier=2.0, slippage_multiplier=2.0
    )
    stress_3x = run_realistic_backtest(
        df, probs, regimes, contract_specs, prob_threshold=base_threshold, spread_multiplier=3.0, slippage_multiplier=3.0
    )
    return {
        "threshold_sensitivity": sensitivity,
        "stress_2x_spread_slippage": {
            "trades": stress_2x.get("total_trades", 0),
            "net_return_pct": stress_2x.get("net_return_pct", 0.0),
            "profit_factor": stress_2x.get("profit_factor", 0.0),
            "max_dd_pct": stress_2x.get("max_drawdown_pct", 0.0),
        },
        "stress_3x_spread_slippage": {
            "trades": stress_3x.get("total_trades", 0),
            "net_return_pct": stress_3x.get("net_return_pct", 0.0),
            "profit_factor": stress_3x.get("profit_factor", 0.0),
            "max_dd_pct": stress_3x.get("max_drawdown_pct", 0.0),
        },
    }
