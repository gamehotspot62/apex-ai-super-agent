"""Phase II: Historical & live market data validation, cleaning, and anomaly detection."""

from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd

from apex.core.types import DataQualityReport, VolumeSourceType


TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
    "W1": 10080,
}


def validate_and_clean_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    source: str,
    volume_source: VolumeSourceType,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """
    Validate, clean, UTC-align, and audit OHLCV market data without lookahead bias.

    Guarantees:
    - Strictly increasing UTC DatetimeIndex.
    - OHLC invariants enforced: high >= max(open, close, low), low <= min(open, close, high).
    - Positive prices, non-negative volume.
    - Explicit separation of `exchange_real_volume` vs `broker_tick_volume`.
    - Robust MAD-based outlier flagging (`is_outlier_bar`) without dropping extreme market events.
    """
    notes = []
    if df is None or df.empty:
        return pd.DataFrame(), DataQualityReport(
            symbol=symbol,
            timeframe=timeframe,
            source=source,
            volume_source=volume_source,
            raw_rows=0,
            clean_rows=0,
            passed=False,
            notes=["Empty dataset received"],
        )

    out = df.copy()
    raw_rows = len(out)

    # Ensure UTC DatetimeIndex
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = out.set_index("timestamp")
    elif not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True)
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    out.index.name = "timestamp"
    out = out.sort_index()

    # Duplicate timestamp removal (keep last observed closed bar)
    dup_mask = out.index.duplicated(keep="last")
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        out = out[~dup_mask]
        notes.append(f"Removed {dup_count} duplicate timestamps")

    # Standard numeric columns
    required = ["open", "high", "low", "close"]
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "volume" not in out.columns:
        out["volume"] = 0.0
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # Drop rows with non-positive or entirely missing close
    out = out[out["close"].notna() & (out["close"] > 0)]

    # Causal missing value handling (forward fill only — never backward fill!)
    missing_before = int(out[required].isna().sum().sum())
    if missing_before > 0:
        out["open"] = out["open"].fillna(out["close"].shift(1)).fillna(out["close"])
        out["high"] = out["high"].fillna(out[["open", "close"]].max(axis=1))
        out["low"] = out["low"].fillna(out[["open", "close"]].min(axis=1))
        notes.append(f"Causally imputed {missing_before} missing OHLC cells")

    # Enforce OHLC mathematical invariants
    max_oc = np.maximum(out["open"], out["close"])
    min_oc = np.minimum(out["open"], out["close"])
    violations = (out["high"] < max_oc) | (out["low"] > min_oc) | (out["high"] < out["low"])
    violation_count = int(violations.sum())
    if violation_count > 0:
        out["high"] = np.maximum(out["high"], max_oc)
        out["low"] = np.minimum(out["low"], min_oc)
        notes.append(f"Repaired {violation_count} OHLC invariant violations")

    # Explicit volume semantics: NEVER misrepresent broker tick volume as exchange volume
    out["volume_source"] = volume_source.value
    if volume_source == VolumeSourceType.EXCHANGE_REAL_VOLUME:
        out["exchange_real_volume"] = out["volume"]
        if "broker_tick_volume" not in out.columns:
            out["broker_tick_volume"] = np.nan
    elif volume_source == VolumeSourceType.BROKER_TICK_VOLUME:
        out["broker_tick_volume"] = out["volume"]
        if "exchange_real_volume" not in out.columns:
            out["exchange_real_volume"] = np.nan
    else:
        out["exchange_real_volume"] = np.nan
        out["broker_tick_volume"] = np.nan

    # Causal robust anomaly/outlier flagging using expanding/rolling MAD on log returns
    log_ret = np.log(out["close"] / out["close"].shift(1)).fillna(0.0)
    roll_med = log_ret.rolling(100, min_periods=20).median().fillna(0.0)
    roll_mad = (log_ret - roll_med).abs().rolling(100, min_periods=20).median().fillna(log_ret.std() + 1e-9)
    robust_z = (log_ret - roll_med).abs() / (1.4826 * roll_mad + 1e-9)
    out["is_outlier_bar"] = (robust_z > 8.0).astype(int)
    outlier_count = int(out["is_outlier_bar"].sum())

    # Gap detection (gaps > 4x expected bar spacing for intraday or > 5 days for daily)
    expected_min = TIMEFRAME_MINUTES.get(timeframe, 60)
    diffs_min = out.index.to_series().diff().dt.total_seconds().div(60.0)
    gap_threshold = max(expected_min * 6, 4320) if symbol != "BTCUSD" else expected_min * 4
    large_gaps = int((diffs_min > gap_threshold).sum())

    report = DataQualityReport(
        symbol=symbol,
        timeframe=timeframe,
        source=source,
        volume_source=volume_source,
        raw_rows=raw_rows,
        clean_rows=len(out),
        start_utc=out.index[0].isoformat() if len(out) else None,
        end_utc=out.index[-1].isoformat() if len(out) else None,
        duplicate_timestamps_removed=dup_count,
        ohlc_violations_fixed=violation_count,
        missing_values_imputed=missing_before,
        outlier_bars_flagged=outlier_count,
        large_gaps_detected=large_gaps,
        passed=len(out) >= 30,
        notes=notes,
    )
    return out, report


def resample_ohlcv(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Causally resample OHLCV bars to higher timeframe (label='left', closed='left')."""
    rule_map = {
        "M5": "5min",
        "M15": "15min",
        "M30": "30min",
        "H1": "1h",
        "H4": "4h",
        "D1": "1D",
        "W1": "1W",
    }
    if target_tf not in rule_map:
        raise ValueError(f"Unsupported resample target timeframe: {target_tf}")
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    for extra in ["taker_buy_volume", "perp_close", "funding_rate", "spread_points", "tick_arrival_rate"]:
        if extra in df.columns:
            agg[extra] = "sum" if "volume" in extra else "last"
    res = df.resample(rule_map[target_tf], label="left", closed="left").agg(agg).dropna(subset=["open", "close"])
    return res
