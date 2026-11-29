"""APEX Cloud Intelligence Engine: Background Market Refresher, v2 Meta-Gated Inference & MT5 Cloud API."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from apex.agents.multi_agent import SupervisoryMasterIntelligenceAgent
from apex.core.config import ApexConfig
from apex.core.types import OperatingMode, SignalEnvelope, SignalStage, VolumeSourceType
from apex.data.acquisition import (
    HistoricalDataPipeline,
    fetch_binance_funding_rates,
    fetch_binance_klines,
    fetch_yahoo_chart,
)
from apex.data.validation import resample_ohlcv, validate_and_clean_ohlcv
from apex.features.pipeline import build_feature_matrix
from apex.models.meta_strategy import build_meta_features
from apex.models.trainer import AssetModelBundle
from apex.regime.engine import MarketRegimeEngine
from apex.risk.manager import PortfolioState, RiskManager
from apex.signals.engine import ImmutableSignalLedger

logger = logging.getLogger("apex.cloud")


def verify_api_key(provided_key: Optional[str]) -> bool:
    """Constant-time API key verification. Open only if APEX_API_KEY env var is unset (local dev)."""
    expected = os.getenv("APEX_API_KEY", "").strip()
    if not expected:
        return True
    if not provided_key:
        return False
    return hmac.compare_digest(provided_key.strip(), expected)


class CloudIntelligenceService:
    """
    24/7 Cloud-native APEX runtime (Linux/Windows container compatible; zero MT5 binary required).
    - Periodically refreshes recent live exchange bars (Binance / Yahoo Finance) or falls back to cached bars.
    - Runs all 12 APEX agents + optional v2 Meta-Labeling gate.
    - Publishes flat MT5-compatible signal payloads for MQL5 WebRequest polling.
    - Receives & persists MQL5 execution acknowledgements and broker telemetry.
    """

    def __init__(self, config: ApexConfig) -> None:
        self.config = config
        self.data_pipe = HistoricalDataPipeline(config)
        self.risk_mgr = RiskManager(config)
        self.ledger = ImmutableSignalLedger(config.path("audit_db_path"))
        self.models_dir = config.path("models_dir")
        self.latest_envelopes: Dict[str, SignalEnvelope] = {}
        self.latest_flat_signals: Dict[str, Dict[str, Any]] = {}
        self.broker_telemetry: Dict[str, Any] = {
            "equity_usd": 10000.0,
            "balance_usd": 10000.0,
            "peak_equity_usd": 10000.0,
            "open_positions_total": 0,
            "is_demo_account": True,
            "last_ack_utc": None,
        }
        self.acks_history: List[Dict[str, Any]] = []
        self.last_refresh_utc: Optional[str] = None
        self._bg_task: Optional[asyncio.Task] = None
        self._init_cloud_ack_table()

    def _init_cloud_ack_table(self) -> None:
        db_path = self.config.path("audit_db_path")
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cloud_execution_acks (
                    ack_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    received_utc TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    canonical_symbol TEXT NOT NULL,
                    broker_symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT,
                    ticket INTEGER,
                    lots REAL,
                    equity_usd REAL,
                    spread_points REAL
                )
                """
            )
            conn.commit()

    def _load_master_and_meta(self) -> tuple[SupervisoryMasterIntelligenceAgent, Dict[str, Any]]:
        bundles: Dict[str, AssetModelBundle] = {}
        regimes: Dict[str, MarketRegimeEngine] = {}
        meta_bundles: Dict[str, Any] = {}
        for sym in self.config.enabled_assets:
            tf = self.config.get_asset(sym).get("modeling", {}).get("primary_timeframe", "H1")
            bundles[sym] = AssetModelBundle.load(self.models_dir, sym, tf)
            reg_path = self.models_dir / sym / f"{sym}_{tf}_regime.joblib"
            regimes[sym] = joblib.load(reg_path) if reg_path.exists() else MarketRegimeEngine()
            meta_path = self.models_dir / sym / f"{sym}_{tf}_meta_v2.joblib"
            if meta_path.exists():
                meta_bundles[sym] = joblib.load(meta_path)

        master = SupervisoryMasterIntelligenceAgent(
            config=self.config,
            bundles=bundles,
            regime_engines=regimes,
            risk_manager=self.risk_mgr,
            ledger=self.ledger,
            mt5_bridge=None,
        )
        return master, meta_bundles

    def _fetch_recent_live_bars(self, sym: str) -> Optional[pd.DataFrame]:
        """Fetch latest ~30 days of live H1 bars from public exchange APIs for cloud inference."""
        try:
            if sym == "BTCUSD":
                spot = fetch_binance_klines("BTCUSDT", interval="1h", days=30, futures=False, max_requests=2)
                perp = fetch_binance_klines("BTCUSDT", interval="1h", days=30, futures=True, max_requests=2)
                fund = fetch_binance_funding_rates("BTCUSDT", days=30, max_requests=1)
                if spot.empty:
                    return None
                merged = spot.copy()
                if not perp.empty:
                    pa = perp.reindex(merged.index)
                    merged["perp_close"] = pa["close"]
                    merged["spot_perp_basis_bps"] = ((merged["perp_close"] - merged["close"]) / merged["close"]) * 10000.0
                if not fund.empty:
                    merged["funding_rate"] = fund.reindex(merged.index, method="ffill")["funding_rate"].fillna(0.0)
                clean, rep = validate_and_clean_ohlcv(
                    merged, "BTCUSD", "H1", "binance:live_cloud", VolumeSourceType.EXCHANGE_REAL_VOLUME
                )
                return clean if rep.passed else None
            else:
                ticker = self.config.get_asset(sym)["data_sources"]["primary_exchange_proxy"]
                raw = fetch_yahoo_chart(ticker, interval="1h", range_str="60d", timeout=15)
                clean, rep = validate_and_clean_ohlcv(
                    raw, sym, "H1", f"yahoo:{ticker}:live_cloud", VolumeSourceType.EXCHANGE_REAL_VOLUME
                )
                return clean if rep.passed else None
        except Exception as exc:
            logger.warning("Cloud live fetch fallback for %s (using persisted dataset): %s", sym, exc)
            return None

    def _build_flat_mt5_payload(
        self,
        envelope: SignalEnvelope,
        meta_prob: Optional[float] = None,
        vol_exp_prob: Optional[float] = None,
        meta_gate_passed: bool = True,
    ) -> Dict[str, Any]:
        """Convert SignalEnvelope into the exact flat JSON payload consumed by APEX_AI_SuperAgent.mq5."""
        allow_live = bool(self.config.global_cfg.get("project", {}).get("allow_live_execution", False))
        execute_authorized = (
            envelope.operating_mode == OperatingMode.FULLY_AUTOMATED
            and envelope.stage == SignalStage.STAGE_5_AUTHORIZED_EXECUTION
            and envelope.risk.approved
            and meta_gate_passed
            and allow_live
        )
        now_epoch = int(datetime.now(timezone.utc).timestamp())
        max_age = int(self.config.broker.get("stale_signal_max_age_seconds", 120))
        return {
            "signal_id": envelope.signal_id,
            "canonical_symbol": envelope.symbol,
            "broker_symbol": envelope.broker_symbol,
            "timeframe": envelope.timeframe,
            "timestamp_utc": envelope.timestamp_utc,
            "epoch_utc": now_epoch,
            "expires_epoch_utc": now_epoch + max_age,
            "operating_mode": envelope.operating_mode.value,
            "stage": envelope.stage.value,
            "direction": envelope.direction.value,
            "execute_authorized": execute_authorized,
            "current_price": envelope.current_price,
            "entry_zone_low": envelope.entry_zone_low,
            "entry_zone_high": envelope.entry_zone_high,
            "stop_loss": envelope.risk.stop_loss or envelope.invalidation_level,
            "take_profit": envelope.risk.take_profit or envelope.target_zone_1,
            "target_zone_2": envelope.target_zone_2,
            "invalidation_level": envelope.invalidation_level,
            "recommended_lots": envelope.risk.recommended_lots if execute_authorized else 0.0,
            "prob_bullish": envelope.prediction.prob_bullish,
            "prob_bearish": envelope.prediction.prob_bearish,
            "prob_range": envelope.prediction.prob_range,
            "meta_prob": round(meta_prob, 4) if meta_prob is not None else 0.0,
            "vol_exp_prob": round(vol_exp_prob, 4) if vol_exp_prob is not None else 0.0,
            "meta_gate_passed": meta_gate_passed,
            "confidence": envelope.prediction.confidence,
            "estimated_rr": envelope.prediction.estimated_rr,
            "regime": envelope.regime.regime.value,
            "h4_bias": envelope.structure.h4_bias.value,
            "h1_bias": envelope.structure.h1_bias.value,
            "last_structure_event": envelope.structure.last_structure_event,
            "nearest_bsl": envelope.structure.nearest_bsl or 0.0,
            "nearest_ssl": envelope.structure.nearest_ssl or 0.0,
            "pdh": envelope.structure.pdh or 0.0,
            "pdl": envelope.structure.pdl or 0.0,
            "supervisory_decision": envelope.supervisory_decision,
            "top_feature": envelope.prediction.top_features[0]["feature"] if envelope.prediction.top_features else "none",
            "alerts_count": len(envelope.leading_feature_alerts),
            "magic_number": int(self.config.get_asset(envelope.symbol)["asset"].get("magic_number", 775000)),
        }

    def run_refresh_cycle(self, fetch_live: bool = False) -> Dict[str, Any]:
        """Execute a synchronized cloud inference pass for all enabled assets."""
        master, meta_bundles = self._load_master_and_meta()
        portfolio = PortfolioState(
            equity_usd=float(self.broker_telemetry.get("equity_usd", 10000.0)),
            balance_usd=float(self.broker_telemetry.get("balance_usd", 10000.0)),
            peak_equity_usd=float(self.broker_telemetry.get("peak_equity_usd", 10000.0)),
            open_positions_total=int(self.broker_telemetry.get("open_positions_total", 0)),
            is_demo_account=bool(self.broker_telemetry.get("is_demo_account", True)),
            broker_connected=True,
            data_age_seconds=0.0,
        )

        out: Dict[str, Any] = {}
        for sym in self.config.enabled_assets:
            tf = self.config.get_asset(sym).get("modeling", {}).get("primary_timeframe", "H1")
            df = self._fetch_recent_live_bars(sym) if fetch_live else None
            if df is None or len(df) < 120:
                df = self.data_pipe.load_dataset(sym, tf).tail(500)
            cross = self.data_pipe.load_cross_assets(sym)
            htf = resample_ohlcv(df, "H4") if len(df) >= 200 else self.data_pipe.load_dataset(sym, "H4").tail(200)
            broker_sym = self.config.get_asset(sym)["asset"]["broker_symbol_candidates"][0]

            env = master.run_cycle(
                symbol=sym,
                raw_df=df,
                timeframe=tf,
                cross_assets=cross,
                higher_tf_df=htf,
                portfolio=portfolio,
                broker_symbol=broker_sym,
            )

            # Evaluate Stage-2 v2 Meta-Labeling gate if available
            meta_p: Optional[float] = None
            vol_p: Optional[float] = None
            meta_ok = True
            if sym in meta_bundles:
                feats = build_feature_matrix(df, sym, cross_assets=cross, higher_tf_df=htf, include_slow_fractal=True)
                ens_p, _, vol_arr = master.bundles[sym].predict_proba_calibrated(feats.tail(5))
                vol_p = float(vol_arr[-1])
                X_meta = build_meta_features(feats.tail(5), ens_p, vol_arr)
                mb = meta_bundles[sym]
                X_meta = X_meta.reindex(columns=mb["meta_feature_names"])
                meta_p = float(mb["meta_model"].predict_proba(X_meta)[-1, 1])
                sel_p = mb["selected_params"]
                meta_ok = (meta_p >= float(sel_p.get("meta_threshold", 0.55))) and (
                    vol_p >= float(sel_p.get("vol_threshold", 0.45))
                )

            self.latest_envelopes[sym] = env
            self.latest_flat_signals[sym] = self._build_flat_mt5_payload(env, meta_p, vol_p, meta_ok)
            out[sym] = env.model_dump()

        self.last_refresh_utc = datetime.now(timezone.utc).isoformat()
        return out

    def record_cloud_ack(self, ack: Dict[str, Any]) -> Dict[str, Any]:
        """Persist MQL5 execution acknowledgement & update live broker telemetry."""
        now_utc = datetime.now(timezone.utc).isoformat()
        eq = ack.get("equity_usd")
        if eq is not None and float(eq) > 0:
            self.broker_telemetry["equity_usd"] = float(eq)
            self.broker_telemetry["peak_equity_usd"] = max(
                float(self.broker_telemetry.get("peak_equity_usd", float(eq))), float(eq)
            )
        if ack.get("open_positions_total") is not None:
            self.broker_telemetry["open_positions_total"] = int(ack["open_positions_total"])
        self.broker_telemetry["last_ack_utc"] = now_utc

        db_path = self.config.path("audit_db_path")
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                INSERT INTO cloud_execution_acks (
                    received_utc, signal_id, canonical_symbol, broker_symbol,
                    status, detail, ticket, lots, equity_usd, spread_points
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc,
                    str(ack.get("signal_id", "")),
                    str(ack.get("canonical_symbol", "")),
                    str(ack.get("broker_symbol", "")),
                    str(ack.get("status", "UNKNOWN")),
                    str(ack.get("detail", "")),
                    int(ack.get("ticket", 0)),
                    float(ack.get("lots", 0.0)),
                    float(ack.get("equity_usd", 0.0)),
                    float(ack.get("spread_points", 0.0)),
                ),
            )
            conn.commit()
        record = {"received_utc": now_utc, **ack}
        self.acks_history.insert(0, record)
        self.acks_history = self.acks_history[:100]
        return record

    async def start_background_loop(self, interval_seconds: int = 300) -> None:
        """Continuous cloud scheduler loop refreshing live exchange data & signals."""
        async def _loop() -> None:
            while True:
                try:
                    await asyncio.to_thread(self.run_refresh_cycle, True)
                    logger.info("Cloud scheduled refresh completed at %s", self.last_refresh_utc)
                except Exception as exc:
                    logger.error("Cloud background refresh error: %s", exc)
                await asyncio.sleep(max(30, interval_seconds))

        if self._bg_task is None or self._bg_task.done():
            self._bg_task = asyncio.create_task(_loop())

    def stop_background_loop(self) -> None:
        if self._bg_task is not None and not self._bg_task.done():
            self._bg_task.cancel()
