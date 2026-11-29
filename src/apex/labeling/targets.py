"""Phase V: Objective Future Price Action Target Labeling Framework.

Implements:
- ATR-adjusted Triple-Barrier labeling (Upper TP barrier, Lower SL barrier, Vertical time barrier)
- Multi-horizon forward return & volatility-scaled directional classification
- Maximum Favorable Excursion (MFE) & Maximum Adverse Excursion (MAE)
- Time-to-event (bars until first barrier hit)
- Volatility expansion event labeling (direction-agnostic range expansion target)
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import pandas as pd

from apex.features.pipeline import _compute_atr


def create_triple_barrier_labels(
    df: pd.DataFrame,
    atr_period: int = 14,
    tp_atr_mult: float = 1.5,
    sl_atr_mult: float = 1.0,
    vertical_bars: int = 12,
) -> pd.DataFrame:
    """
    Create strictly forward-looking Triple-Barrier targets and path excursion metrics.

    Labels (`tb_label`):
      +1 : Bullish directional breakout (upper barrier +tp_atr_mult*ATR touched before lower barrier)
      -1 : Bearish directional breakdown (lower barrier -sl_atr_mult*ATR touched before upper barrier)
       0 : Range-bound / time-expired (neither symmetric barrier hit within vertical_bars)

    Note: Uses symmetrical +/- tp_atr_mult*ATR for unbiased directional classification, while also
    recording asymmetric tradeable MFE/MAE and volatility expansion labels.
    """
    n = len(df)
    closes = df["close"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    atr = _compute_atr(df, atr_period).to_numpy(dtype=np.float64)

    tb_label = np.full(n, np.nan)
    tb_exit_bar = np.full(n, np.nan)
    tb_event_end_idx = np.full(n, np.nan)
    fwd_ret_h = np.full(n, np.nan)
    mfe_up_atr = np.full(n, np.nan)
    mae_up_atr = np.full(n, np.nan)
    vol_expansion_label = np.full(n, np.nan)
    fwd_max_range_atr = np.full(n, np.nan)

    for i in range(n - vertical_bars):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        entry = closes[i]
        # Symmetric directional barriers at +/- tp_atr_mult * ATR so bullish & bearish labels are unbiased
        upper = entry + tp_atr_mult * a
        lower = entry - tp_atr_mult * a

        fut_h = highs[i + 1 : i + 1 + vertical_bars]
        fut_l = lows[i + 1 : i + 1 + vertical_bars]
        fut_c = closes[i + 1 : i + 1 + vertical_bars]

        hit_up = np.where(fut_h >= upper)[0]
        hit_dn = np.where(fut_l <= lower)[0]

        first_up = int(hit_up[0]) + 1 if len(hit_up) > 0 else vertical_bars + 1
        first_dn = int(hit_dn[0]) + 1 if len(hit_dn) > 0 else vertical_bars + 1

        if first_up < first_dn and first_up <= vertical_bars:
            tb_label[i] = 1.0
            tb_exit_bar[i] = first_up
            tb_event_end_idx[i] = i + first_up
        elif first_dn < first_up and first_dn <= vertical_bars:
            tb_label[i] = -1.0
            tb_exit_bar[i] = first_dn
            tb_event_end_idx[i] = i + first_dn
        else:
            tb_label[i] = 0.0
            tb_exit_bar[i] = vertical_bars
            tb_event_end_idx[i] = i + vertical_bars

        fwd_ret_h[i] = np.log(fut_c[-1] / entry)
        mfe_up_atr[i] = (np.max(fut_h) - entry) / a
        mae_up_atr[i] = (entry - np.min(fut_l)) / a
        max_rng_atr = (np.max(fut_h) - np.min(fut_l)) / a
        fwd_max_range_atr[i] = max_rng_atr
        # Significant price/volatility expansion event (range > 2.2x barrier or directional move > 1.5 ATR)
        vol_expansion_label[i] = 1.0 if max_rng_atr >= (tp_atr_mult * 1.8) else 0.0

    labels = pd.DataFrame(
        {
            "tb_label": tb_label,
            "tb_time_to_event": tb_exit_bar,
            "tb_event_end_idx": tb_event_end_idx,
            "fwd_log_return": fwd_ret_h,
            "fwd_mfe_long_atr": mfe_up_atr,
            "fwd_mae_long_atr": mae_up_atr,
            "fwd_max_range_atr": fwd_max_range_atr,
            "vol_expansion_label": vol_expansion_label,
            "atr_14": atr,
        },
        index=df.index,
    )
    return labels


def compute_multi_horizon_returns(
    df: pd.DataFrame,
    horizons_bars: Tuple[int, ...] = (1, 3, 6, 12, 24),
) -> pd.DataFrame:
    """Compute forward log returns across multiple bar horizons for lead-lag discovery."""
    c = df["close"].astype(float)
    out = pd.DataFrame(index=df.index)
    for h in horizons_bars:
        out[f"fwd_ret_{h}b"] = np.log(c.shift(-h) / c)
        out[f"fwd_abs_ret_{h}b"] = out[f"fwd_ret_{h}b"].abs()
    return out
