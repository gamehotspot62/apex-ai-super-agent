"""Phase IX: Multi-Stage Early Signal Generation & Immutable SQLite Signal Audit Ledger.

Implements Stages 1-6:
- Stage 1: Market Surveillance (leading feature monitoring)
- Stage 2: Early Opportunity Alert (preliminary direction before threshold confirmation)
- Stage 3: High-Probability Predictive Signal (calibrated probability >= validated threshold)
- Stage 4: Trade Readiness (cost, regime, adverse excursion, R:R checks)
- Stage 5: Authorized Execution (only if risk approved AND automated trading explicitly enabled)
- Stage 6: Post-Signal Monitoring (outcome tracking without EVER modifying original signal rows)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from apex.core.types import (
    Direction,
    OperatingMode,
    PredictionOutput,
    RegimeAssessment,
    RiskDecision,
    SignalEnvelope,
    SignalStage,
)


class ImmutableSignalLedger:
    """
    Append-only SQLite audit log for APEX signals.
    Original signal rows are inserted once and NEVER updated or deleted.
    Post-signal outcomes are recorded in a separate `signal_outcomes` table.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signals_immutable (
                    signal_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    broker_symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    expires_utc TEXT NOT NULL,
                    operating_mode TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    current_price REAL NOT NULL,
                    prob_bullish REAL NOT NULL,
                    prob_bearish REAL NOT NULL,
                    prob_range REAL NOT NULL,
                    confidence REAL NOT NULL,
                    regime TEXT NOT NULL,
                    supervisory_decision TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_outcomes (
                    outcome_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id TEXT NOT NULL,
                    evaluated_utc TEXT NOT NULL,
                    realized_return_pct REAL,
                    mfe_atr REAL,
                    mae_atr REAL,
                    hit_target INTEGER,
                    hit_invalidation INTEGER,
                    execution_pnl_usd REAL,
                    notes TEXT,
                    FOREIGN KEY(signal_id) REFERENCES signals_immutable(signal_id)
                )
                """
            )
            conn.commit()

    def record_signal(self, envelope: SignalEnvelope) -> bool:
        """Insert a timestamped signal permanently; ignores duplicate signal_id to guarantee immutability."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO signals_immutable (
                    signal_id, symbol, broker_symbol, timeframe, timestamp_utc, expires_utc,
                    operating_mode, stage, direction, current_price,
                    prob_bullish, prob_bearish, prob_range, confidence,
                    regime, supervisory_decision, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    envelope.signal_id,
                    envelope.symbol,
                    envelope.broker_symbol,
                    envelope.timeframe,
                    envelope.timestamp_utc,
                    envelope.expires_utc,
                    envelope.operating_mode.value,
                    envelope.stage.value,
                    envelope.direction.value,
                    envelope.current_price,
                    envelope.prediction.prob_bullish,
                    envelope.prediction.prob_bearish,
                    envelope.prediction.prob_range,
                    envelope.prediction.confidence,
                    envelope.regime.regime.value,
                    envelope.supervisory_decision,
                    envelope.model_dump_json(),
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def record_outcome(
        self,
        signal_id: str,
        realized_return_pct: float,
        mfe_atr: float,
        mae_atr: float,
        hit_target: bool,
        hit_invalidation: bool,
        execution_pnl_usd: float = 0.0,
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO signal_outcomes (
                    signal_id, evaluated_utc, realized_return_pct, mfe_atr, mae_atr,
                    hit_target, hit_invalidation, execution_pnl_usd, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal_id,
                    datetime.now(timezone.utc).isoformat(),
                    realized_return_pct,
                    mfe_atr,
                    mae_atr,
                    int(hit_target),
                    int(hit_invalidation),
                    execution_pnl_usd,
                    notes,
                ),
            )
            conn.commit()

    def recent_signals(self, limit: int = 50, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if symbol:
                rows = conn.execute(
                    "SELECT payload_json FROM signals_immutable WHERE symbol = ? ORDER BY timestamp_utc DESC LIMIT ?",
                    (symbol.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM signals_immutable ORDER BY timestamp_utc DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [json.loads(r[0]) for r in rows]


def determine_signal_stage(
    prediction: PredictionOutput,
    regime: RegimeAssessment,
    risk: RiskDecision,
    leading_alerts: List[str],
    validation_passed: bool,
    operating_mode: OperatingMode,
    allow_live_execution: bool,
    min_prob_threshold: float = 0.58,
    early_warning_threshold: float = 0.54,
) -> SignalStage:
    """Progressively classify market intelligence through Stages 1–5 (or ABSTAINED)."""
    top_dir_prob = max(prediction.prob_bullish, prediction.prob_bearish)

    if not regime.tradable:
        return SignalStage.ABSTAINED

    if prediction.abstained or top_dir_prob < early_warning_threshold:
        if leading_alerts:
            return SignalStage.STAGE_1_SURVEILLANCE
        return SignalStage.ABSTAINED

    if top_dir_prob < min_prob_threshold:
        return SignalStage.STAGE_2_EARLY_WARNING

    # Calibrated probability exceeds validated threshold
    if not validation_passed:
        return SignalStage.STAGE_3_HIGH_PROB_SIGNAL

    if not risk.approved:
        return SignalStage.STAGE_3_HIGH_PROB_SIGNAL

    # Passed trade readiness & risk controls
    if operating_mode == OperatingMode.FULLY_AUTOMATED and allow_live_execution:
        return SignalStage.STAGE_5_AUTHORIZED_EXECUTION

    return SignalStage.STAGE_4_TRADE_READINESS
