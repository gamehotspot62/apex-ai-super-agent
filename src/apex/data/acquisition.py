"""Phase II: Historical and live market data acquisition for XAUUSD, BTCUSD, USOIL and cross-assets.

Data provenance & integrity:
- Real exchange-traded volume (COMEX GC=F, NYMEX CL=F, Binance BTCUSDT Spot/Perp) is tagged
  `exchange_real_volume`.
- MT5 CFD broker data (when MT5 terminal is running) is explicitly tagged `broker_tick_volume`
  and never misrepresented as consolidated global institutional volume.
- Cross-asset datasets are aligned strictly causally (lagged where daily bars are mapped to intraday).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from apex.core.config import ApexConfig
from apex.core.types import DataQualityReport, VolumeSourceType
from apex.data.validation import resample_ohlcv, validate_and_clean_ohlcv

logger = logging.getLogger("apex.data.acquisition")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) APEXQuant/1.0"}


def fetch_yahoo_chart(symbol: str, interval: str = "1d", range_str: str = "5y", timeout: int = 20) -> pd.DataFrame:
    """Fetch OHLCV history from Yahoo Finance v8 public chart endpoint."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"interval": interval, "range": range_str, "includePrePost": "false"}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    result = payload.get("chart", {}).get("result")
    if not result:
        return pd.DataFrame()
    r0 = result[0]
    ts = r0.get("timestamp", [])
    quote = r0.get("indicators", {}).get("quote", [{}])[0]
    if not ts:
        return pd.DataFrame()
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, unit="s", utc=True),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    return df.set_index("timestamp").sort_index()


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    days: int = 1825,
    futures: bool = False,
    max_requests: int = 60,
) -> pd.DataFrame:
    """Paginate forward from start_ms to now over Binance Spot or USDT-M Perpetual Futures public klines."""
    base_url = (
        "https://fapi.binance.com/fapi/v1/klines"
        if futures
        else "https://api.binance.com/api/v3/klines"
    )
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)

    all_rows: List[list] = []
    cursor_start = start_ms
    for _ in range(max_requests):
        if cursor_start >= end_ms:
            break
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": 1000,
            "startTime": cursor_start,
            "endTime": end_ms,
        }
        resp = requests.get(base_url, params=params, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        all_rows.extend(batch)
        last_open = int(batch[-1][0])
        if last_open <= cursor_start or len(batch) < 1000:
            break
        cursor_start = last_open + 1
        time.sleep(0.04)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trade_count",
            "taker_buy_volume",
            "taker_buy_quote_volume",
            "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume", "quote_volume", "trade_count", "taker_buy_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
    return df[["open", "high", "low", "close", "volume", "trade_count", "taker_buy_volume"]]


def fetch_binance_funding_rates(symbol: str = "BTCUSDT", days: int = 1825, max_requests: int = 12) -> pd.DataFrame:
    """Fetch historical 8-hour perpetual futures funding rates from Binance public API."""
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows: List[Dict[str, Any]] = []
    cursor_start = start_ms
    for _ in range(max_requests):
        if cursor_start >= end_ms:
            break
        resp = requests.get(
            url,
            params={"symbol": symbol, "limit": 1000, "startTime": cursor_start, "endTime": end_ms},
            headers=HEADERS,
            timeout=20,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_ft = int(batch[-1]["fundingTime"])
        if last_ft <= cursor_start or len(batch) < 1000:
            break
        cursor_start = last_ft + 1
        time.sleep(0.04)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms", utc=True)
    df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
    return df[["funding_rate"]]


def fetch_mt5_ohlcv_if_available(
    broker_symbol: str,
    timeframe_str: str = "H1",
    bars: int = 5000,
) -> Optional[pd.DataFrame]:
    """Attempt to read historical OHLCV + broker tick volume + spread directly from MT5 terminal."""
    try:
        import MetaTrader5 as mt5  # type: ignore
    except Exception:
        return None

    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
        "W1": mt5.TIMEFRAME_W1,
    }
    if timeframe_str not in tf_map:
        return None
    if not mt5.initialize():
        return None
    try:
        mt5.symbol_select(broker_symbol, True)
        rates = mt5.copy_rates_from_pos(broker_symbol, tf_map[timeframe_str], 0, bars)
        if rates is None or len(rates) == 0:
            return None
        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume", "spread": "spread_points"})
        return df.set_index("timestamp")[["open", "high", "low", "close", "volume", "spread_points"]].sort_index()
    finally:
        mt5.shutdown()


class HistoricalDataPipeline:
    """Acquires, validates, synchronizes, and persists multi-timeframe & cross-asset datasets."""

    def __init__(self, config: ApexConfig) -> None:
        self.config = config
        self.raw_dir = config.path("raw_dir")
        self.processed_dir = config.path("processed_dir")

    def _save_dataset(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=True)

    def load_dataset(self, symbol: str, timeframe: str) -> pd.DataFrame:
        p = self.processed_dir / f"{symbol.upper()}_{timeframe.upper()}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Processed dataset not found: {p}")
        return pd.read_csv(p, index_col="timestamp", parse_dates=True)

    def load_cross_assets(self, symbol: str) -> Dict[str, pd.DataFrame]:
        cross_dir = self.processed_dir / "cross_assets" / symbol.upper()
        result: Dict[str, pd.DataFrame] = {}
        if not cross_dir.exists():
            return result
        for f in sorted(cross_dir.glob("*.csv")):
            result[f.stem] = pd.read_csv(f, index_col="timestamp", parse_dates=True)
        return result

    def acquire_all(self) -> Dict[str, Any]:
        """Acquire real historical market data for XAUUSD, BTCUSD, USOIL, and cross-assets."""
        reports: List[Dict[str, Any]] = []

        # 1. XAUUSD via COMEX Gold Futures (GC=F) — real exchange volume
        logger.info("Acquiring XAUUSD (COMEX GC=F) multi-timeframe & cross-asset history...")
        reports.extend(self._acquire_yahoo_asset("XAUUSD", "GC=F", self.config.get_asset("XAUUSD")))

        # 2. BTCUSD via Binance Spot + Perpetual Futures + Funding Rates — real exchange flow
        logger.info("Acquiring BTCUSD (Binance Spot + Perp + Funding) multi-timeframe & cross-asset history...")
        reports.extend(self._acquire_btcusd(self.config.get_asset("BTCUSD")))

        # 3. USOIL via NYMEX WTI Futures (CL=F) — real exchange volume
        logger.info("Acquiring USOIL (NYMEX CL=F) multi-timeframe & cross-asset history...")
        reports.extend(self._acquire_yahoo_asset("USOIL", "CL=F", self.config.get_asset("USOIL")))

        summary_path = self.processed_dir / "data_quality_summary.json"
        summary_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        return {"datasets": len(reports), "summary_path": str(summary_path), "reports": reports}

    def _acquire_yahoo_asset(self, canonical: str, yahoo_ticker: str, asset_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        out_reports: List[Dict[str, Any]] = []
        # D1: 5+ years (7y requested to ensure >=5y clean post-warmup)
        d1_raw = fetch_yahoo_chart(yahoo_ticker, interval="1d", range_str="7y")
        d1_clean, r_d1 = validate_and_clean_ohlcv(
            d1_raw, canonical, "D1", f"yahoo:{yahoo_ticker}", VolumeSourceType.EXCHANGE_REAL_VOLUME
        )
        self._save_dataset(d1_clean, self.processed_dir / f"{canonical}_D1.csv")
        out_reports.append(r_d1.model_dump())

        # W1 resampled from D1
        w1 = resample_ohlcv(d1_clean, "W1")
        w1_clean, r_w1 = validate_and_clean_ohlcv(
            w1, canonical, "W1", f"yahoo:{yahoo_ticker}:resampled", VolumeSourceType.EXCHANGE_REAL_VOLUME
        )
        self._save_dataset(w1_clean, self.processed_dir / f"{canonical}_W1.csv")
        out_reports.append(r_w1.model_dump())

        # H1: Maximum ~730 days (~2 years) from Yahoo Finance
        h1_raw = fetch_yahoo_chart(yahoo_ticker, interval="1h", range_str="730d")
        h1_clean, r_h1 = validate_and_clean_ohlcv(
            h1_raw, canonical, "H1", f"yahoo:{yahoo_ticker}", VolumeSourceType.EXCHANGE_REAL_VOLUME
        )
        self._save_dataset(h1_clean, self.processed_dir / f"{canonical}_H1.csv")
        out_reports.append(r_h1.model_dump())

        # H4 resampled from H1
        h4 = resample_ohlcv(h1_clean, "H4")
        h4_clean, r_h4 = validate_and_clean_ohlcv(
            h4, canonical, "H4", f"yahoo:{yahoo_ticker}:resampled", VolumeSourceType.EXCHANGE_REAL_VOLUME
        )
        self._save_dataset(h4_clean, self.processed_dir / f"{canonical}_H4.csv")
        out_reports.append(r_h4.model_dump())

        # M15 & M5: Max 60 days from Yahoo Finance
        for tf, iv in [("M15", "15m"), ("M5", "5m")]:
            try:
                raw_intraday = fetch_yahoo_chart(yahoo_ticker, interval=iv, range_str="60d")
                cl, rep = validate_and_clean_ohlcv(
                    raw_intraday, canonical, tf, f"yahoo:{yahoo_ticker}", VolumeSourceType.EXCHANGE_REAL_VOLUME
                )
                self._save_dataset(cl, self.processed_dir / f"{canonical}_{tf}.csv")
                out_reports.append(rep.model_dump())
            except Exception as exc:
                logger.warning("Failed intraday %s %s: %s", canonical, tf, exc)

        # Cross-assets (Daily 7y + Hourly 730d where available)
        cross_dir = self.processed_dir / "cross_assets" / canonical
        cross_dir.mkdir(parents=True, exist_ok=True)
        for name, ticker in asset_cfg.get("data_sources", {}).get("cross_assets", {}).items():
            try:
                cdf_d1 = fetch_yahoo_chart(ticker, interval="1d", range_str="7y")
                cdf_d1, rep_c = validate_and_clean_ohlcv(
                    cdf_d1, f"{canonical}_CROSS_{name.upper()}", "D1", f"yahoo:{ticker}", VolumeSourceType.EXCHANGE_REAL_VOLUME
                )
                self._save_dataset(cdf_d1, cross_dir / f"{name}_D1.csv")
                out_reports.append(rep_c.model_dump())
            except Exception as exc:
                logger.warning("Cross-asset D1 failed %s (%s): %s", name, ticker, exc)
            try:
                cdf_h1 = fetch_yahoo_chart(ticker, interval="1h", range_str="730d")
                if not cdf_h1.empty:
                    cdf_h1, _ = validate_and_clean_ohlcv(
                        cdf_h1, f"{canonical}_CROSS_{name.upper()}", "H1", f"yahoo:{ticker}", VolumeSourceType.EXCHANGE_REAL_VOLUME
                    )
                    self._save_dataset(cdf_h1, cross_dir / f"{name}_H1.csv")
            except Exception as exc:
                logger.warning("Cross-asset H1 unavailable %s (%s): %s", name, ticker, exc)

        return out_reports

    def _acquire_btcusd(self, asset_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        out_reports: List[Dict[str, Any]] = []
        # 5 full years of Binance BTCUSDT Spot H1 (~43,800 bars)
        spot_h1 = fetch_binance_klines("BTCUSDT", interval="1h", days=1825, futures=False, max_requests=48)
        perp_h1 = fetch_binance_klines("BTCUSDT", interval="1h", days=1825, futures=True, max_requests=48)
        funding = fetch_binance_funding_rates("BTCUSDT", days=1825, max_requests=8)

        # Merge genuine perpetual microstructure causally onto spot H1
        merged = spot_h1.copy()
        if not perp_h1.empty:
            perp_aligned = perp_h1.reindex(merged.index)
            merged["perp_close"] = perp_aligned["close"]
            merged["perp_volume"] = perp_aligned["volume"]
            merged["perp_taker_buy_volume"] = perp_aligned["taker_buy_volume"]
            merged["spot_perp_basis_bps"] = ((merged["perp_close"] - merged["close"]) / merged["close"]) * 10000.0
        if not funding.empty:
            # Causal forward-fill of last settled 8h funding rate
            f_aligned = funding.reindex(merged.index, method="ffill")
            merged["funding_rate"] = f_aligned["funding_rate"].fillna(0.0)

        h1_clean, r_h1 = validate_and_clean_ohlcv(
            merged, "BTCUSD", "H1", "binance:BTCUSDT_spot+perp", VolumeSourceType.EXCHANGE_REAL_VOLUME
        )
        self._save_dataset(h1_clean, self.processed_dir / "BTCUSD_H1.csv")
        out_reports.append(r_h1.model_dump())

        # Resample H4, D1, W1 from clean 5y H1
        for tf in ["H4", "D1", "W1"]:
            rs = resample_ohlcv(h1_clean, tf)
            cl, rep = validate_and_clean_ohlcv(
                rs, "BTCUSD", tf, "binance:BTCUSDT:resampled", VolumeSourceType.EXCHANGE_REAL_VOLUME
            )
            self._save_dataset(cl, self.processed_dir / f"BTCUSD_{tf}.csv")
            out_reports.append(rep.model_dump())

        # Recent M15 and M5 from Binance (60 days)
        for tf, iv, reqs in [("M15", "15m", 7), ("M5", "5m", 18)]:
            try:
                raw_tf = fetch_binance_klines("BTCUSDT", interval=iv, days=60, futures=False, max_requests=reqs)
                cl, rep = validate_and_clean_ohlcv(
                    raw_tf, "BTCUSD", tf, "binance:BTCUSDT", VolumeSourceType.EXCHANGE_REAL_VOLUME
                )
                self._save_dataset(cl, self.processed_dir / f"BTCUSD_{tf}.csv")
                out_reports.append(rep.model_dump())
            except Exception as exc:
                logger.warning("Failed BTCUSD %s: %s", tf, exc)

        # Cross-assets (Nasdaq, DXY, VIX)
        cross_dir = self.processed_dir / "cross_assets" / "BTCUSD"
        cross_dir.mkdir(parents=True, exist_ok=True)
        for name, ticker in asset_cfg.get("data_sources", {}).get("cross_assets", {}).items():
            try:
                cdf_d1 = fetch_yahoo_chart(ticker, interval="1d", range_str="7y")
                cdf_d1, rep_c = validate_and_clean_ohlcv(
                    cdf_d1, f"BTCUSD_CROSS_{name.upper()}", "D1", f"yahoo:{ticker}", VolumeSourceType.EXCHANGE_REAL_VOLUME
                )
                self._save_dataset(cdf_d1, cross_dir / f"{name}_D1.csv")
                out_reports.append(rep_c.model_dump())
            except Exception as exc:
                logger.warning("BTC cross-asset D1 failed %s: %s", name, exc)

        return out_reports
