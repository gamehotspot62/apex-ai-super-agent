"""Strict shared schemas and domain types for the APEX platform."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class OperatingMode(str, Enum):
    INTELLIGENCE = "INTELLIGENCE"
    SEMI_AUTOMATED = "SEMI_AUTOMATED"
    FULLY_AUTOMATED = "FULLY_AUTOMATED"


class SignalStage(str, Enum):
    STAGE_1_SURVEILLANCE = "STAGE_1_SURVEILLANCE"
    STAGE_2_EARLY_WARNING = "STAGE_2_EARLY_WARNING"
    STAGE_3_HIGH_PROB_SIGNAL = "STAGE_3_HIGH_PROB_SIGNAL"
    STAGE_4_TRADE_READINESS = "STAGE_4_TRADE_READINESS"
    STAGE_5_AUTHORIZED_EXECUTION = "STAGE_5_AUTHORIZED_EXECUTION"
    STAGE_6_POST_SIGNAL_MONITORING = "STAGE_6_POST_SIGNAL_MONITORING"
    ABSTAINED = "ABSTAINED"


class MarketRegime(str, Enum):
    STRONG_BULLISH_TREND = "STRONG_BULLISH_TREND"
    WEAK_BULLISH_TREND = "WEAK_BULLISH_TREND"
    STRONG_BEARISH_TREND = "STRONG_BEARISH_TREND"
    WEAK_BEARISH_TREND = "WEAK_BEARISH_TREND"
    RANGE_CONSOLIDATION = "RANGE_CONSOLIDATION"
    ACCUMULATION_LIKE = "ACCUMULATION_LIKE"
    DISTRIBUTION_LIKE = "DISTRIBUTION_LIKE"
    LOW_VOL_COMPRESSION = "LOW_VOL_COMPRESSION"
    HIGH_VOL_EXPANSION = "HIGH_VOL_EXPANSION"
    NEWS_DRIVEN_VOLATILITY = "NEWS_DRIVEN_VOLATILITY"
    TREND_TRANSITION = "TREND_TRANSITION"
    ABNORMAL_UNCERTAIN = "ABNORMAL_UNCERTAIN"


class Direction(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class VolumeSourceType(str, Enum):
    EXCHANGE_REAL_VOLUME = "exchange_real_volume"
    BROKER_TICK_VOLUME = "broker_tick_volume"
    UNAVAILABLE = "unavailable"


class DataQualityReport(BaseModel):
    symbol: str
    timeframe: str
    source: str
    volume_source: VolumeSourceType
    raw_rows: int
    clean_rows: int
    start_utc: Optional[str] = None
    end_utc: Optional[str] = None
    duplicate_timestamps_removed: int = 0
    ohlc_violations_fixed: int = 0
    missing_values_imputed: int = 0
    outlier_bars_flagged: int = 0
    large_gaps_detected: int = 0
    passed: bool = True
    notes: List[str] = Field(default_factory=list)


class StructureSnapshot(BaseModel):
    symbol: str
    timeframe: str
    timestamp_utc: str
    h4_bias: Direction = Direction.NEUTRAL
    h1_bias: Direction = Direction.NEUTRAL
    last_structure_event: str = "NONE"
    bos_direction: int = 0
    choch_direction: int = 0
    mss_direction: int = 0
    nearest_bsl: Optional[float] = None
    nearest_ssl: Optional[float] = None
    pdh: Optional[float] = None
    pdl: Optional[float] = None
    in_premium_zone: bool = False
    liquidity_sweep: int = 0
    fvg_imbalance: int = 0


class RegimeAssessment(BaseModel):
    symbol: str
    timestamp_utc: str
    regime: MarketRegime
    hmm_state: int = -1
    hmm_state_probs: List[float] = Field(default_factory=list)
    volatility_percentile: float = 50.0
    trend_strength: float = 0.0
    transition_probability: float = 0.0
    tradable: bool = True
    recommended_model_weights: Dict[str, float] = Field(default_factory=dict)


class PredictionOutput(BaseModel):
    symbol: str
    timeframe: str
    timestamp_utc: str
    horizon_minutes: int
    prob_bullish: float
    prob_bearish: float
    prob_range: float
    predicted_direction: Direction
    abstained: bool
    expected_move_atr: float
    expected_move_price: float
    expected_adverse_excursion_atr: float
    expected_volatility_atr: float
    confidence: float
    estimated_rr: float
    calibration_method: str = "isotonic"
    model_version: str = "untrained"
    model_agreement: float = 0.0
    top_features: List[Dict[str, Any]] = Field(default_factory=list)


class RiskDecision(BaseModel):
    approved: bool
    reasons: List[str] = Field(default_factory=list)
    recommended_lots: float = 0.0
    risk_amount_usd: float = 0.0
    risk_pct: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    invalidation_level: Optional[float] = None
    estimated_rr: float = 0.0


class SignalEnvelope(BaseModel):
    signal_id: str
    symbol: str
    broker_symbol: str
    timeframe: str
    timestamp_utc: str
    expires_utc: str
    operating_mode: OperatingMode
    stage: SignalStage
    direction: Direction
    current_price: float
    current_spread_points: float
    entry_zone_low: float
    entry_zone_high: float
    invalidation_level: float
    target_zone_1: float
    target_zone_2: float
    regime: RegimeAssessment
    structure: StructureSnapshot
    prediction: PredictionOutput
    risk: RiskDecision
    leading_feature_alerts: List[str] = Field(default_factory=list)
    cross_asset_summary: Dict[str, float] = Field(default_factory=dict)
    validation_passed: bool = False
    validation_notes: List[str] = Field(default_factory=list)
    supervisory_decision: str = "HOLD"
    supervisory_rationale: str = ""
