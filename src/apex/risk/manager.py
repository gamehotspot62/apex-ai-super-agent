"""Phase X: Independent Institutional Risk Management Engine.

This module acts as an independent hard-veto layer capable of overriding any AI prediction.
Strictly forbids Martingale, grid recovery, or uncontrolled hedging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set
import math

from apex.core.config import ApexConfig
from apex.core.types import Direction, MarketRegime, PredictionOutput, RegimeAssessment, RiskDecision, StructureSnapshot


@dataclass
class PortfolioState:
    equity_usd: float = 10000.0
    balance_usd: float = 10000.0
    peak_equity_usd: float = 10000.0
    free_margin_usd: float = 10000.0
    margin_level_pct: float = 9999.0
    daily_pnl_usd: float = 0.0
    weekly_pnl_usd: float = 0.0
    open_positions_total: int = 0
    open_positions_by_symbol: Dict[str, int] = field(default_factory=dict)
    open_risk_pct_by_group: Dict[str, float] = field(default_factory=dict)
    is_demo_account: bool = True
    broker_connected: bool = True
    data_age_seconds: float = 0.0
    in_news_blackout: bool = False
    kill_switch_active: bool = False
    recent_signal_timestamps: Dict[str, float] = field(default_factory=dict)


class RiskManager:
    """Deterministic risk veto, volatility-adjusted sizing, and protective stop/target calculator."""

    def __init__(self, config: ApexConfig) -> None:
        self.config = config
        self.global_risk = config.risk
        self._manual_kill_switch = bool(self.global_risk.get("emergency_kill_switch", False))

    def activate_kill_switch(self, reason: str = "Manual emergency stop") -> None:
        self._manual_kill_switch = True

    def reset_kill_switch(self) -> None:
        self._manual_kill_switch = False

    @property
    def kill_switch_active(self) -> bool:
        return self._manual_kill_switch

    def evaluate(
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
        now_ts: Optional[float] = None,
    ) -> RiskDecision:
        """
        Evaluate whether a directional prediction satisfies EVERY mandatory risk control.
        Returns RiskDecision(approved=False, reasons=[...]) on ANY violation.
        """
        reasons: List[str] = []
        asset_cfg = self.config.get_asset(symbol)
        specs = contract_specs or asset_cfg.get("asset", {}).get("contract_specs_default", {})
        risk_ov = asset_cfg.get("risk_overrides", {})
        now_ts = now_ts or datetime.now(timezone.utc).timestamp()

        # 1. Kill switch & connectivity & stale data
        if self._manual_kill_switch or portfolio.kill_switch_active:
            reasons.append("KILL_SWITCH_ACTIVE")
        if not portfolio.broker_connected:
            reasons.append("BROKER_CONNECTION_LOST")
        max_stale = float(self.global_risk.get("max_data_staleness_seconds", 180))
        if portfolio.data_age_seconds > max_stale:
            reasons.append(f"STALE_DATA ({portfolio.data_age_seconds:.1f}s > {max_stale:.0f}s)")

        # 2. Signal quality / abstention / regime tradability
        if prediction.abstained or prediction.predicted_direction == Direction.NEUTRAL:
            reasons.append("MODEL_ABSTAINED_OR_NEUTRAL")
        if not regime.tradable or regime.regime in (
            MarketRegime.NEWS_DRIVEN_VOLATILITY,
            MarketRegime.ABNORMAL_UNCERTAIN,
        ):
            reasons.append(f"UNTRADABLE_REGIME ({regime.regime.value})")
        if portfolio.in_news_blackout:
            reasons.append("ECONOMIC_NEWS_BLACKOUT_WINDOW")

        # 3. Spread protection
        max_spread = float(specs.get("max_allowed_spread_points", 100.0))
        if current_spread_points > max_spread:
            reasons.append(f"SPREAD_TOO_WIDE ({current_spread_points:.1f} > {max_spread:.1f} pts)")

        # 4. Drawdown, daily loss, weekly loss, margin protection
        equity = max(portfolio.equity_usd, 1.0)
        peak = max(portfolio.peak_equity_usd, equity)
        dd_pct = ((peak - equity) / peak) * 100.0
        daily_loss_pct = (-min(portfolio.daily_pnl_usd, 0.0) / equity) * 100.0
        weekly_loss_pct = (-min(portfolio.weekly_pnl_usd, 0.0) / equity) * 100.0

        max_dd = float(self.global_risk.get("max_portfolio_drawdown_pct", 10.0))
        max_daily = float(self.global_risk.get("max_daily_loss_pct", 2.0))
        max_weekly = float(self.global_risk.get("max_weekly_loss_pct", 5.0))
        min_margin = float(self.global_risk.get("min_free_margin_level_pct", 300.0))

        if dd_pct >= max_dd:
            reasons.append(f"MAX_DRAWDOWN_BREACHED ({dd_pct:.2f}% >= {max_dd:.2f}%)")
        if daily_loss_pct >= max_daily:
            reasons.append(f"MAX_DAILY_LOSS_BREACHED ({daily_loss_pct:.2f}% >= {max_daily:.2f}%)")
        if weekly_loss_pct >= max_weekly:
            reasons.append(f"MAX_WEEKLY_LOSS_BREACHED ({weekly_loss_pct:.2f}% >= {max_weekly:.2f}%)")
        if portfolio.margin_level_pct < min_margin:
            reasons.append(f"LOW_MARGIN_LEVEL ({portfolio.margin_level_pct:.1f}% < {min_margin:.1f}%)")

        # 5. Position count, correlation exposure, and duplicate-order cooldown
        max_pos = int(self.global_risk.get("max_simultaneous_positions", 3))
        max_per_asset = int(self.global_risk.get("max_positions_per_asset", 1))
        if portfolio.open_positions_total >= max_pos:
            reasons.append(f"MAX_SIMULTANEOUS_POSITIONS ({portfolio.open_positions_total} >= {max_pos})")
        if portfolio.open_positions_by_symbol.get(symbol, 0) >= max_per_asset:
            reasons.append(f"MAX_POSITIONS_FOR_{symbol}")

        cooldown = float(self.global_risk.get("duplicate_signal_cooldown_seconds", 900))
        last_sig_ts = portfolio.recent_signal_timestamps.get(symbol, 0.0)
        if last_sig_ts > 0 and (now_ts - last_sig_ts) < cooldown:
            reasons.append(f"DUPLICATE_COOLDOWN_ACTIVE ({now_ts - last_sig_ts:.0f}s < {cooldown:.0f}s)")

        # 6. Compute ATR & structure-aware SL / TP and volatility-adjusted position sizing
        base_risk_pct = float(
            risk_ov.get("risk_per_trade_pct", self.global_risk.get("default_risk_per_trade_pct", 0.50))
        )
        max_risk_pct = float(self.global_risk.get("max_risk_per_trade_pct", 1.00))
        # Scale risk conservatively in elevated volatility or drawdown
        vol_scale = 0.70 if regime.volatility_percentile > 80.0 else 1.0
        dd_scale = 0.50 if dd_pct > (0.5 * max_dd) else 1.0
        effective_risk_pct = min(base_risk_pct * vol_scale * dd_scale, max_risk_pct)

        corr_group = str(risk_ov.get("correlation_group", symbol))
        max_corr_pct = float(self.global_risk.get("max_correlated_exposure_pct", 1.50))
        current_corr_pct = float(portfolio.open_risk_pct_by_group.get(corr_group, 0.0))
        if current_corr_pct + effective_risk_pct > max_corr_pct:
            reasons.append(
                f"CORRELATED_EXPOSURE_LIMIT ({current_corr_pct + effective_risk_pct:.2f}% > {max_corr_pct:.2f}%)"
            )

        sl_mult = float(risk_ov.get("sl_atr_multiplier", 1.5))
        tp_mult = float(risk_ov.get("tp_atr_multiplier", 2.25))
        safe_atr = max(current_atr, current_price * 1e-4)
        sl_dist = sl_mult * safe_atr
        tp_dist = tp_mult * safe_atr

        if prediction.predicted_direction == Direction.BULLISH:
            sl = current_price - sl_dist
            if structure.nearest_ssl is not None and structure.nearest_ssl < current_price:
                struct_sl = structure.nearest_ssl - 0.25 * safe_atr
                if 0.8 * safe_atr <= (current_price - struct_sl) <= 2.5 * safe_atr:
                    sl = struct_sl
                    sl_dist = current_price - sl
            tp = current_price + max(tp_dist, 1.5 * sl_dist)
        elif prediction.predicted_direction == Direction.BEARISH:
            sl = current_price + sl_dist
            if structure.nearest_bsl is not None and structure.nearest_bsl > current_price:
                struct_sl = structure.nearest_bsl + 0.25 * safe_atr
                if 0.8 * safe_atr <= (struct_sl - current_price) <= 2.5 * safe_atr:
                    sl = struct_sl
                    sl_dist = sl - current_price
            tp = current_price - max(tp_dist, 1.5 * sl_dist)
        else:
            sl = current_price - sl_dist
            tp = current_price + tp_dist

        est_rr = abs(tp - current_price) / max(sl_dist, 1e-9)
        if est_rr < 1.2:
            reasons.append(f"INSUFFICIENT_REWARD_RISK ({est_rr:.2f} < 1.20)")

        # Exact contract-specification lot sizing
        contract_size = float(specs.get("contract_size", 1.0))
        vol_min = float(specs.get("volume_min", 0.01))
        vol_max = float(specs.get("volume_max", 50.0))
        vol_step = float(specs.get("volume_step", 0.01))
        digits = int(specs.get("digits", 2))

        risk_usd = equity * (effective_risk_pct / 100.0)
        loss_per_lot_usd = sl_dist * contract_size
        raw_lots = risk_usd / max(loss_per_lot_usd, 1e-9)
        stepped_lots = math.floor(raw_lots / vol_step) * vol_step
        lots = round(min(max(stepped_lots, 0.0), vol_max), 4)
        if lots < vol_min and not reasons:
            # Never silently oversize beyond allowed risk; reject if equity is too small for min lot
            if (vol_min * loss_per_lot_usd) <= equity * (max_risk_pct / 100.0):
                lots = vol_min
            else:
                reasons.append(f"MIN_LOT_EXCEEDS_RISK_BUDGET (min={vol_min}, risk_usd={risk_usd:.2f})")

        approved = len(reasons) == 0
        return RiskDecision(
            approved=approved,
            reasons=reasons if reasons else ["ALL_RISK_CONTROLS_PASSED"],
            recommended_lots=lots if approved else 0.0,
            risk_amount_usd=round(lots * loss_per_lot_usd, 2) if approved else 0.0,
            risk_pct=round((lots * loss_per_lot_usd / equity) * 100.0, 4) if approved else 0.0,
            stop_loss=round(sl, digits),
            take_profit=round(tp, digits),
            invalidation_level=round(sl, digits),
            estimated_rr=round(est_rr, 3),
        )
