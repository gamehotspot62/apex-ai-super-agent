"""Phase VIII: APEX AI Super Agent — 12-Agent Modular Quantitative Orchestration Architecture.

All numerical trading decisions are strictly deterministic and quantitative.
Each agent has clear inputs, outputs, error boundaries, and decision authority:
  Agent 1  - MarketDataIntelligenceAgent
  Agent 2  - MarketStructureIntelligenceAgent
  Agent 3  - LeadingFeatureSurveillanceAgent
  Agent 4  - CrossAssetIntelligenceAgent
  Agent 5  - MarketRegimeIntelligenceAgent
  Agent 6  - PredictiveMLAgent
  Agent 7  - EarlyWarningIntelligenceAgent
  Agent 8  - SignalValidationAgent
  Agent 9  - RiskManagementAgent
  Agent 10 - MT5ExecutionAgent
  Agent 11 - PerformanceSelfLearningAgent
  Agent 12 - SupervisoryMasterIntelligenceAgent
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from apex.core.config import ApexConfig
from apex.core.types import (
    Direction,
    MarketRegime,
    OperatingMode,
    PredictionOutput,
    RegimeAssessment,
    RiskDecision,
    SignalEnvelope,
    SignalStage,
    StructureSnapshot,
    VolumeSourceType,
)
from apex.data.validation import validate_and_clean_ohlcv
from apex.features.pipeline import _compute_atr, build_feature_matrix
from apex.models.trainer import AssetModelBundle
from apex.regime.engine import MarketRegimeEngine
from apex.risk.manager import PortfolioState, RiskManager
from apex.signals.engine import ImmutableSignalLedger, determine_signal_stage

logger = logging.getLogger("apex.agents")


class MarketDataIntelligenceAgent:
    """Agent 1: Validates and synchronizes live/historical market bars and cross-asset feeds."""

    def process(
        self,
        raw_df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        source: str = "mt5_or_exchange",
        volume_source: VolumeSourceType = VolumeSourceType.EXCHANGE_REAL_VOLUME,
    ) -> Tuple[pd.DataFrame, bool, List[str]]:
        clean_df, report = validate_and_clean_ohlcv(raw_df, symbol, timeframe, source, volume_source)
        return clean_df, report.passed, report.notes


class MarketStructureIntelligenceAgent:
    """Agent 2: Extracts causal multi-timeframe market structure, BOS/CHOCH/MSS, and liquidity pools."""

    def analyze(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str, timeframe: str) -> StructureSnapshot:
        last = features.iloc[-1]
        ts = str(features.index[-1])
        htf = float(last.get("struct_htf_bias", 0.0))
        ema_a = float(last.get("struct_ema_align", 0.0))
        h4_bias = Direction.BULLISH if htf > 0.2 else (Direction.BEARISH if htf < -0.2 else Direction.NEUTRAL)
        h1_bias = Direction.BULLISH if ema_a > 0.2 else (Direction.BEARISH if ema_a < -0.2 else Direction.NEUTRAL)

        bos = int(round(float(last.get("struct_bos", 0.0))))
        choch = int(round(float(last.get("struct_choch", 0.0))))
        mss = int(round(float(last.get("struct_mss", 0.0))))
        event = "NONE"
        if mss != 0:
            event = "BULLISH_MSS" if mss > 0 else "BEARISH_MSS"
        elif choch != 0:
            event = "BULLISH_CHOCH" if choch > 0 else "BEARISH_CHOCH"
        elif bos != 0:
            event = "BULLISH_BOS" if bos > 0 else "BEARISH_BOS"

        close = float(df["close"].iloc[-1])
        atr = float(_compute_atr(df, 14).iloc[-1])
        dist_sh = float(last.get("struct_dist_sh_atr", np.nan))
        dist_sl = float(last.get("struct_dist_sl_atr", np.nan))
        dist_pdh = float(last.get("liq_dist_pdh_atr", np.nan))
        dist_pdl = float(last.get("liq_dist_pdl_atr", np.nan))

        bsl = round(close + dist_sh * atr, 4) if np.isfinite(dist_sh) else None
        ssl = round(close - dist_sl * atr, 4) if np.isfinite(dist_sl) else None
        pdh = round(close + dist_pdh * atr, 4) if np.isfinite(dist_pdh) else None
        pdl = round(close - dist_pdl * atr, 4) if np.isfinite(dist_pdl) else None

        sweep = int(round(float(last.get("liq_ssl_sweep", 0.0)) - float(last.get("liq_bsl_sweep", 0.0))))
        fvg_val = float(last.get("liq_fvg_imbalance", 0.0))
        fvg_dir = 1 if fvg_val > 0.1 else (-1 if fvg_val < -0.1 else 0)

        return StructureSnapshot(
            symbol=symbol,
            timeframe=timeframe,
            timestamp_utc=ts,
            h4_bias=h4_bias,
            h1_bias=h1_bias,
            last_structure_event=event,
            bos_direction=bos,
            choch_direction=choch,
            mss_direction=mss,
            nearest_bsl=bsl,
            nearest_ssl=ssl,
            pdh=pdh,
            pdl=pdl,
            in_premium_zone=bool(float(last.get("liq_premium_discount_pos", 0.5)) > 0.5),
            liquidity_sweep=sweep,
            fvg_imbalance=fvg_dir,
        )


class LeadingFeatureSurveillanceAgent:
    """Agent 3: Monitors validated leading features for abnormal excursions prior to price breakout."""

    def scan(self, features: pd.DataFrame, bundle: Optional[AssetModelBundle] = None) -> List[str]:
        alerts: List[str] = []
        last = features.iloc[-1]
        if float(last.get("vol_squeeze_on", 0.0)) > 0.5:
            alerts.append("VOLATILITY_SQUEEZE_COMPRESSION")
        if abs(float(last.get("div_obv_price", 0.0))) > 1.75:
            side = "BULLISH" if float(last["div_obv_price"]) > 0 else "BEARISH"
            alerts.append(f"{side}_OBV_PRICE_DIVERGENCE")
        if abs(float(last.get("div_mfi_price", 0.0))) > 1.75:
            side = "BULLISH" if float(last["div_mfi_price"]) > 0 else "BEARISH"
            alerts.append(f"{side}_MFI_PRICE_DIVERGENCE")
        if float(last.get("vol_spike_flag", 0.0)) > 0.5:
            alerts.append("ABNORMAL_VOLUME_SPIKE")
        if float(last.get("liq_bsl_sweep", 0.0)) > 0.5:
            alerts.append("BUY_SIDE_LIQUIDITY_SWEEP")
        if float(last.get("liq_ssl_sweep", 0.0)) > 0.5:
            alerts.append("SELL_SIDE_LIQUIDITY_SWEEP")

        if bundle is not None:
            for item in bundle.explain_row(last, top_k=3):
                if abs(item["z_score"]) >= 2.0:
                    alerts.append(f"EXTREME_LEADING_FEATURE:{item['feature']} (z={item['z_score']:+.2f})")
        return alerts


class CrossAssetIntelligenceAgent:
    """Agent 4: Summarizes causal intermarket & crypto-derivative leading context."""

    def summarize(self, features: pd.DataFrame) -> Dict[str, float]:
        last = features.iloc[-1]
        summary: Dict[str, float] = {}
        for col in features.columns:
            if col.startswith("xasset_") and np.isfinite(last[col]):
                summary[col] = round(float(last[col]), 5)
        return summary


class MarketRegimeIntelligenceAgent:
    """Agent 5: Delegates to the hybrid HMM + structural regime classification engine."""

    def __init__(self, regime_engine: MarketRegimeEngine) -> None:
        self.engine = regime_engine

    def assess(self, features: pd.DataFrame, symbol: str) -> RegimeAssessment:
        return self.engine.assess_latest(features, symbol)


class PredictiveMLAgent:
    """Agent 6: Generates calibrated directional & volatility expansion probabilities with abstention."""

    def predict(
        self,
        features: pd.DataFrame,
        df: pd.DataFrame,
        bundle: AssetModelBundle,
        regime: RegimeAssessment,
        symbol: str,
        timeframe: str,
        horizon_minutes: int = 720,
        min_prob_threshold: float = 0.58,
    ) -> PredictionOutput:
        latest_row = features.iloc[[-1]]
        probs, agreement, vol_exp = bundle.predict_proba_calibrated(
            latest_row, regime_weights=regime.recommended_model_weights
        )
        p_bear, p_range, p_bull = float(probs[0, 0]), float(probs[0, 1]), float(probs[0, 2])
        vol_exp_prob = float(vol_exp[0])

        atr_val = float(_compute_atr(df, 14).iloc[-1])
        if not np.isfinite(atr_val) or atr_val <= 0:
            atr_val = float(df["close"].iloc[-1]) * 0.005

        max_dir_p = max(p_bull, p_bear)
        abstained = (max_dir_p < min_prob_threshold) or (not regime.tradable)
        if abstained:
            direction = Direction.NEUTRAL
        else:
            direction = Direction.BULLISH if p_bull >= p_bear else Direction.BEARISH

        exp_move_atr = round(1.5 * (0.7 + 0.6 * vol_exp_prob), 3)
        exp_mae_atr = round(0.9 * (1.2 - 0.3 * max_dir_p), 3)
        est_rr = round(exp_move_atr / max(exp_mae_atr, 0.25), 3)

        return PredictionOutput(
            symbol=symbol,
            timeframe=timeframe,
            timestamp_utc=str(features.index[-1]),
            horizon_minutes=horizon_minutes,
            prob_bullish=round(p_bull, 4),
            prob_bearish=round(p_bear, 4),
            prob_range=round(p_range, 4),
            predicted_direction=direction,
            abstained=abstained,
            expected_move_atr=exp_move_atr,
            expected_move_price=round(exp_move_atr * atr_val, 4),
            expected_adverse_excursion_atr=exp_mae_atr,
            expected_volatility_atr=round(atr_val * (1.0 + 0.4 * vol_exp_prob), 4),
            confidence=round(max_dir_p, 4),
            estimated_rr=est_rr,
            calibration_method="sigmoid_prefit",
            model_version=bundle.version,
            model_agreement=round(agreement, 3),
            top_features=bundle.explain_row(features.iloc[-1], top_k=5),
        )


class EarlyWarningIntelligenceAgent:
    """Agent 7: Detects emerging pre-breakout conditions (Stage 2) before full confirmation."""

    def evaluate(
        self,
        prediction: PredictionOutput,
        alerts: List[str],
        early_warning_threshold: float = 0.54,
    ) -> Tuple[bool, str]:
        top_p = max(prediction.prob_bullish, prediction.prob_bearish)
        if top_p >= early_warning_threshold or (len(alerts) >= 2 and prediction.expected_move_atr >= 1.5):
            side = "BULLISH" if prediction.prob_bullish >= prediction.prob_bearish else "BEARISH"
            return True, f"Early {side} build-up (p={top_p:.2%}, alerts={len(alerts)})"
        return False, "No early warning condition"


class SignalValidationAgent:
    """Agent 8: Independent cross-verification of model agreement, structure confluence, and costs."""

    def validate(
        self,
        prediction: PredictionOutput,
        structure: StructureSnapshot,
        regime: RegimeAssessment,
        current_spread_points: float,
        max_spread_points: float,
    ) -> Tuple[bool, List[str]]:
        notes: List[str] = []
        ok = True
        if prediction.abstained:
            ok = False
            notes.append("Abstained: calibrated probability below validated threshold")
        if prediction.model_agreement < 0.50:
            ok = False
            notes.append(f"Low ensemble agreement ({prediction.model_agreement:.2f} < 0.50)")
        if not regime.tradable:
            ok = False
            notes.append(f"Regime {regime.regime.value} marked non-tradable")
        if current_spread_points > max_spread_points:
            ok = False
            notes.append(f"Spread {current_spread_points:.1f} exceeds limit {max_spread_points:.1f}")
        # Check strong counter-trend warning against H4 structural bias
        if (
            prediction.predicted_direction == Direction.BULLISH
            and structure.h4_bias == Direction.BEARISH
            and prediction.confidence < 0.65
        ):
            notes.append("Caution: Bullish signal counter to H4 structural bias; requires higher confidence")
            ok = False
        elif (
            prediction.predicted_direction == Direction.BEARISH
            and structure.h4_bias == Direction.BULLISH
            and prediction.confidence < 0.65
        ):
            notes.append("Caution: Bearish signal counter to H4 structural bias; requires higher confidence")
            ok = False
        if ok:
            notes.append("Independent validation passed: agreement, regime, structure, and cost aligned")
        return ok, notes


class RiskManagementAgent:
    """Agent 9: Wraps the independent hard-veto RiskManager."""

    def __init__(self, risk_manager: RiskManager) -> None:
        self.risk_manager = risk_manager

    def decide(
        self,
        symbol: str,
        prediction: PredictionOutput,
        regime: RegimeAssessment,
        structure: StructureSnapshot,
        current_price: float,
        current_atr: float,
        current_spread_points: float,
        portfolio: PortfolioState,
        contract_specs: Optional[Dict[str, Any]] = None,
    ) -> RiskDecision:
        return self.risk_manager.evaluate(
            symbol=symbol,
            prediction=prediction,
            regime=regime,
            structure=structure,
            current_price=current_price,
            current_atr=current_atr,
            current_spread_points=current_spread_points,
            portfolio=portfolio,
            contract_specs=contract_specs,
        )


class MT5ExecutionAgent:
    """Agent 10: Dispatches approved signals to MT5 bridge (respecting OperatingMode)."""

    def __init__(self, bridge: Any = None) -> None:
        self.bridge = bridge

    def dispatch(self, envelope: SignalEnvelope) -> Dict[str, Any]:
        if self.bridge is None:
            return {"dispatched": False, "reason": "No MT5 bridge attached (offline/intelligence run)"}
        return self.bridge.publish_signal(envelope)


class PerformanceSelfLearningAgent:
    """Agent 11: Logs signals immutably and tracks live drift / calibration health."""

    def __init__(self, ledger: ImmutableSignalLedger) -> None:
        self.ledger = ledger

    def record(self, envelope: SignalEnvelope) -> bool:
        return self.ledger.record_signal(envelope)


class SupervisoryMasterIntelligenceAgent:
    """Agent 12: Coordinates Agents 1–11, resolves conflicts, and emits final audited SignalEnvelope."""

    def __init__(
        self,
        config: ApexConfig,
        bundles: Dict[str, AssetModelBundle],
        regime_engines: Dict[str, MarketRegimeEngine],
        risk_manager: RiskManager,
        ledger: ImmutableSignalLedger,
        mt5_bridge: Any = None,
    ) -> None:
        self.config = config
        self.bundles = bundles
        self.agent1_data = MarketDataIntelligenceAgent()
        self.agent2_structure = MarketStructureIntelligenceAgent()
        self.agent3_surveillance = LeadingFeatureSurveillanceAgent()
        self.agent4_cross_asset = CrossAssetIntelligenceAgent()
        self.agent5_regimes = {sym: MarketRegimeIntelligenceAgent(eng) for sym, eng in regime_engines.items()}
        self.agent6_ml = PredictiveMLAgent()
        self.agent7_early_warn = EarlyWarningIntelligenceAgent()
        self.agent8_validator = SignalValidationAgent()
        self.agent9_risk = RiskManagementAgent(risk_manager)
        self.agent10_execution = MT5ExecutionAgent(mt5_bridge)
        self.agent11_learning = PerformanceSelfLearningAgent(ledger)

    def run_cycle(
        self,
        symbol: str,
        raw_df: pd.DataFrame,
        timeframe: str = "H1",
        cross_assets: Optional[Dict[str, pd.DataFrame]] = None,
        higher_tf_df: Optional[pd.DataFrame] = None,
        portfolio: Optional[PortfolioState] = None,
        broker_symbol: Optional[str] = None,
        current_spread_points: Optional[float] = None,
        operating_mode: Optional[OperatingMode] = None,
        volume_source: VolumeSourceType = VolumeSourceType.EXCHANGE_REAL_VOLUME,
    ) -> SignalEnvelope:
        sym = symbol.upper()
        asset_cfg = self.config.get_asset(sym)
        specs = asset_cfg.get("asset", {}).get("contract_specs_default", {})
        mode = operating_mode or self.config.operating_mode
        allow_live = bool(self.config.global_cfg.get("project", {}).get("allow_live_execution", False))
        portfolio = portfolio or PortfolioState()

        # Agent 1: Validate & clean incoming bars
        clean_df, data_ok, data_notes = self.agent1_data.process(
            raw_df, sym, timeframe, volume_source=volume_source
        )
        if not data_ok or len(clean_df) < 60:
            raise ValueError(f"Insufficient validated data for {sym} ({len(clean_df)} bars): {data_notes}")

        # Build causal features
        features = build_feature_matrix(
            clean_df,
            symbol=sym,
            cross_assets=cross_assets,
            higher_tf_df=higher_tf_df,
            include_slow_fractal=True,
        )

        # Agent 2, 3, 4, 5
        structure = self.agent2_structure.analyze(clean_df, features, sym, timeframe)
        bundle = self.bundles[sym]
        alerts = self.agent3_surveillance.scan(features, bundle)
        cross_summary = self.agent4_cross_asset.summarize(features)
        regime_agent = self.agent5_regimes[sym]
        regime = regime_agent.assess(features, sym)

        # Agent 6: Calibrated prediction
        min_p = float(asset_cfg.get("modeling", {}).get("min_calibrated_probability", 0.58))
        early_p = float(asset_cfg.get("modeling", {}).get("early_warning_probability", 0.54))
        prediction = self.agent6_ml.predict(
            features=features,
            df=clean_df,
            bundle=bundle,
            regime=regime,
            symbol=sym,
            timeframe=timeframe,
            horizon_minutes=720 if timeframe == "H1" else 60,
            min_prob_threshold=min_p,
        )

        # Agent 7: Early warning
        ew_active, ew_msg = self.agent7_early_warn.evaluate(prediction, alerts, early_warning_threshold=early_p)
        if ew_active:
            alerts.append(ew_msg)

        # Agent 8: Signal validation
        price = float(clean_df["close"].iloc[-1])
        atr = float(_compute_atr(clean_df, 14).iloc[-1])
        spread = (
            float(current_spread_points)
            if current_spread_points is not None
            else float(specs.get("typical_spread_points", 20.0))
        )
        max_spread = float(specs.get("max_allowed_spread_points", 100.0))
        val_ok, val_notes = self.agent8_validator.validate(prediction, structure, regime, spread, max_spread)

        # Agent 9: Independent Risk Management veto
        risk_decision = self.agent9_risk.decide(
            symbol=sym,
            prediction=prediction,
            regime=regime,
            structure=structure,
            current_price=price,
            current_atr=atr,
            current_spread_points=spread,
            portfolio=portfolio,
            contract_specs=specs,
        )

        # Determine multi-stage progression (Stages 1–5 / ABSTAINED)
        stage = determine_signal_stage(
            prediction=prediction,
            regime=regime,
            risk=risk_decision,
            leading_alerts=alerts,
            validation_passed=val_ok,
            operating_mode=mode,
            allow_live_execution=allow_live,
            min_prob_threshold=min_p,
            early_warning_threshold=early_p,
        )

        digits = int(specs.get("digits", 2))
        half_zone = 0.25 * atr
        inv_level = risk_decision.invalidation_level or (
            round(price - 1.5 * atr, digits) if prediction.predicted_direction != Direction.BEARISH else round(price + 1.5 * atr, digits)
        )
        if prediction.predicted_direction == Direction.BEARISH:
            t1 = round(price - 1.5 * atr, digits)
            t2 = round(price - 2.5 * atr, digits)
            sup_decision = "SELL_AUTHORIZED" if stage == SignalStage.STAGE_5_AUTHORIZED_EXECUTION else (
                "SELL_READY_MANUAL_APPROVAL" if stage == SignalStage.STAGE_4_TRADE_READINESS else "WATCH_BEARISH"
            )
        elif prediction.predicted_direction == Direction.BULLISH:
            t1 = round(price + 1.5 * atr, digits)
            t2 = round(price + 2.5 * atr, digits)
            sup_decision = "BUY_AUTHORIZED" if stage == SignalStage.STAGE_5_AUTHORIZED_EXECUTION else (
                "BUY_READY_MANUAL_APPROVAL" if stage == SignalStage.STAGE_4_TRADE_READINESS else "WATCH_BULLISH"
            )
        else:
            t1 = round(price + 1.5 * atr, digits)
            t2 = round(price - 1.5 * atr, digits)
            sup_decision = "ABSTAIN_NO_TRADE"

        now_dt = datetime.now(timezone.utc)
        expires_dt = now_dt + timedelta(seconds=int(self.config.broker.get("stale_signal_max_age_seconds", 120)))
        resolved_broker_sym = broker_symbol or asset_cfg["asset"]["broker_symbol_candidates"][0]

        rationale = (
            f"Mode={mode.value} | Stage={stage.value} | Regime={regime.regime.value} | "
            f"P(Bull)={prediction.prob_bullish:.2%}, P(Bear)={prediction.prob_bearish:.2%}, P(Range)={prediction.prob_range:.2%} | "
            f"RiskApproved={risk_decision.approved} ({'; '.join(risk_decision.reasons[:2])})"
        )

        envelope = SignalEnvelope(
            signal_id=f"APEX-{sym}-{now_dt.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}",
            symbol=sym,
            broker_symbol=resolved_broker_sym,
            timeframe=timeframe,
            timestamp_utc=now_dt.isoformat(),
            expires_utc=expires_dt.isoformat(),
            operating_mode=mode,
            stage=stage,
            direction=prediction.predicted_direction,
            current_price=round(price, digits),
            current_spread_points=round(spread, 2),
            entry_zone_low=round(price - half_zone, digits),
            entry_zone_high=round(price + half_zone, digits),
            invalidation_level=round(inv_level, digits),
            target_zone_1=t1,
            target_zone_2=t2,
            regime=regime,
            structure=structure,
            prediction=prediction,
            risk=risk_decision,
            leading_feature_alerts=alerts,
            cross_asset_summary=cross_summary,
            validation_passed=val_ok,
            validation_notes=val_notes,
            supervisory_decision=sup_decision,
            supervisory_rationale=rationale,
        )

        # Agent 11: Permanent immutable audit record
        self.agent11_learning.record(envelope)

        # Agent 10: Dispatch to MT5 bridge (for HUD display in Intelligence Mode or execution if authorized)
        self.agent10_execution.dispatch(envelope)
        return envelope
