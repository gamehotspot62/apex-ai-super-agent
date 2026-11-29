"""Phase XII: Python <-> MetaTrader 5 / Exness Integration & Atomic Bridge Layer.

Supports:
- Official Python `MetaTrader5` API for direct account telemetry, live OHLCV/ticks,
  contract specification discovery, and order reconciliation.
- Automatic Exness symbol suffix detection (`XAUUSDm`, `BTCUSDm`, `USOILm`, bare, `c`, `r`, `z`).
- Atomic JSON File Channel (`MQL5/Files/APEX/` or `Common/Files/APEX/`) for resilient,
  sandbox-native communication with `APEX_AI_SuperAgent.mq5`.
- Heartbeat monitoring, stale-signal rejection, UUID tracking, zero hardcoded credentials.
- Strict operating mode enforcement (defaults to INTELLIGENCE; never sends live trades
  unless FULLY_AUTOMATED + allow_live_execution + approved RiskDecision).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from apex.core.config import ApexConfig
from apex.core.types import OperatingMode, SignalEnvelope, SignalStage
from apex.risk.manager import PortfolioState

logger = logging.getLogger("apex.mt5.bridge")


def resolve_default_mt5_common_bridge_dir(subdir: str = "APEX") -> Path:
    """Resolve MT5 Common Files directory on Windows or fallback to local runtime bridge folder."""
    override = os.getenv("APEX_MT5_BRIDGE_DIR")
    if override:
        p = Path(override)
        p.mkdir(parents=True, exist_ok=True)
        return p
    appdata = os.getenv("APPDATA")
    if appdata:
        common = Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files" / subdir
        try:
            common.mkdir(parents=True, exist_ok=True)
            return common
        except OSError:
            pass
    fallback = Path.cwd() / "runtime_bridge" / subdir
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    """Atomically write JSON (write temp file in same dir, then os.replace) so MQL5 never reads partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return path


class ExnessMT5Bridge:
    """Unified Exness MT5 connector + atomic JSON signal bridge to APEX_AI_SuperAgent.mq5."""

    def __init__(self, config: ApexConfig, bridge_dir: Optional[Path] = None) -> None:
        self.config = config
        self.bridge_dir = bridge_dir or resolve_default_mt5_common_bridge_dir(
            config.broker.get("common_files_subdir", "APEX")
        )
        self.signals_dir = self.bridge_dir / "signals"
        self.acks_dir = self.bridge_dir / "acks"
        self.signals_dir.mkdir(parents=True, exist_ok=True)
        self.acks_dir.mkdir(parents=True, exist_ok=True)
        self.connected = False
        self.account_info: Dict[str, Any] = {}
        self.symbol_map: Dict[str, str] = {}
        self.contract_specs_cache: Dict[str, Dict[str, Any]] = {}

    def connect(self) -> bool:
        """Connect to the local Windows MetaTrader 5 terminal without hardcoded secrets."""
        try:
            import MetaTrader5 as mt5  # type: ignore
        except Exception as exc:
            logger.warning("MetaTrader5 Python library unavailable: %s", exc)
            self.connected = False
            return False

        term_path = os.getenv("APEX_MT5_TERMINAL_PATH")
        login_raw = os.getenv("APEX_MT5_LOGIN")
        password = os.getenv("APEX_MT5_PASSWORD")
        server = os.getenv("APEX_MT5_SERVER")

        init_kwargs: Dict[str, Any] = {}
        if term_path and Path(term_path).exists():
            init_kwargs["path"] = term_path
        if login_raw and password and server:
            init_kwargs["login"] = int(login_raw)
            init_kwargs["password"] = password
            init_kwargs["server"] = server

        ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
        if not ok:
            logger.warning("MT5 initialize failed: %s (running in offline intelligence mode)", mt5.last_error())
            self.connected = False
            return False

        acc = mt5.account_info()
        if acc is not None:
            self.account_info = {
                "login": acc.login,
                "server": acc.server,
                "company": acc.company,
                "currency": acc.currency,
                "balance": float(acc.balance),
                "equity": float(acc.equity),
                "margin_free": float(acc.margin_free),
                "margin_level": float(acc.margin_level) if acc.margin_level else 9999.0,
                "is_demo": acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
            }
        self.connected = True
        self._discover_exness_symbols(mt5)
        self.write_heartbeat()
        return True

    def disconnect(self) -> None:
        if self.connected:
            try:
                import MetaTrader5 as mt5  # type: ignore
                mt5.shutdown()
            except Exception:
                pass
            self.connected = False

    def _discover_exness_symbols(self, mt5: Any) -> None:
        """Automatically map canonical assets (XAUUSD, BTCUSD, USOIL) to broker-specific suffixed symbols."""
        all_syms = mt5.symbols_get() or []
        available = {s.name: s for s in all_syms}
        for canonical in self.config.enabled_assets:
            asset_cfg = self.config.get_asset(canonical)
            candidates = asset_cfg["asset"].get("broker_symbol_candidates", [canonical])
            matched = None
            for cand in candidates:
                if cand in available:
                    matched = cand
                    break
            if matched is None:
                for name in available:
                    if name.upper().startswith(canonical.upper()):
                        matched = name
                        break
            if matched:
                mt5.symbol_select(matched, True)
                info = mt5.symbol_info(matched)
                self.symbol_map[canonical] = matched
                if info is not None:
                    self.contract_specs_cache[canonical] = {
                        "broker_symbol": matched,
                        "contract_size": float(info.trade_contract_size),
                        "volume_min": float(info.volume_min),
                        "volume_max": float(info.volume_max),
                        "volume_step": float(info.volume_step),
                        "tick_size": float(info.trade_tick_size or info.point),
                        "digits": int(info.digits),
                        "current_spread_points": float(info.spread),
                        "max_allowed_spread_points": float(
                            asset_cfg.get("asset", {}).get("contract_specs_default", {}).get("max_allowed_spread_points", 100.0)
                        ),
                    }
                logger.info("Auto-mapped %s -> Exness MT5 symbol '%s'", canonical, matched)

    def resolve_broker_symbol(self, canonical: str) -> str:
        if canonical in self.symbol_map:
            return self.symbol_map[canonical]
        return self.config.get_asset(canonical)["asset"]["broker_symbol_candidates"][0]

    def get_portfolio_state(self) -> PortfolioState:
        """Read real-time account equity, margin, and open positions from MT5 if connected."""
        if not self.connected:
            return PortfolioState(broker_connected=False, is_demo_account=True)
        try:
            import MetaTrader5 as mt5  # type: ignore

            acc = mt5.account_info()
            positions = mt5.positions_get() or []
            pos_by_sym: Dict[str, int] = {}
            for p in positions:
                for canonical, broker_sym in self.symbol_map.items():
                    if p.symbol == broker_sym:
                        pos_by_sym[canonical] = pos_by_sym.get(canonical, 0) + 1
            return PortfolioState(
                equity_usd=float(acc.equity) if acc else 10000.0,
                balance_usd=float(acc.balance) if acc else 10000.0,
                peak_equity_usd=max(float(acc.balance), float(acc.equity)) if acc else 10000.0,
                free_margin_usd=float(acc.margin_free) if acc else 10000.0,
                margin_level_pct=float(acc.margin_level) if acc and acc.margin_level else 9999.0,
                open_positions_total=len(positions),
                open_positions_by_symbol=pos_by_sym,
                is_demo_account=(acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO) if acc else True,
                broker_connected=True,
                data_age_seconds=0.0,
            )
        except Exception as exc:
            logger.error("Failed reading MT5 portfolio state: %s", exc)
            return PortfolioState(broker_connected=False)

    def write_heartbeat(self, extra: Optional[Dict[str, Any]] = None) -> Path:
        payload = {
            "service": "APEX_PYTHON_ENGINE",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch_utc": int(datetime.now(timezone.utc).timestamp()),
            "connected_mt5": self.connected,
            "operating_mode": self.config.operating_mode.value,
            "symbols": self.symbol_map,
        }
        if extra:
            payload.update(extra)
        return atomic_write_json(self.bridge_dir / "heartbeat_python.json", payload)

    def publish_signal(self, envelope: SignalEnvelope) -> Dict[str, Any]:
        """
        Atomically publish signal JSON for APEX_AI_SuperAgent.mq5.
        The EA reads this file to render chart overlays/HUD in all modes and ONLY executes orders
        when `execute_authorized == true` AND the EA's own local risk/mode inputs permit execution.
        """
        execute_authorized = (
            envelope.operating_mode == OperatingMode.FULLY_AUTOMATED
            and envelope.stage == SignalStage.STAGE_5_AUTHORIZED_EXECUTION
            and envelope.risk.approved
            and bool(self.config.global_cfg.get("project", {}).get("allow_live_execution", False))
        )
        flat_payload = {
            "signal_id": envelope.signal_id,
            "canonical_symbol": envelope.symbol,
            "broker_symbol": envelope.broker_symbol,
            "timeframe": envelope.timeframe,
            "timestamp_utc": envelope.timestamp_utc,
            "epoch_utc": int(datetime.now(timezone.utc).timestamp()),
            "expires_epoch_utc": int(datetime.now(timezone.utc).timestamp())
            + int(self.config.broker.get("stale_signal_max_age_seconds", 120)),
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
        target_file = self.signals_dir / f"signal_{envelope.symbol.upper()}.json"
        atomic_write_json(target_file, flat_payload)
        self.write_heartbeat({"last_signal_id": envelope.signal_id})
        return {"dispatched": True, "path": str(target_file), "execute_authorized": execute_authorized}

    def read_execution_acks(self) -> List[Dict[str, Any]]:
        """Read execution acknowledgement JSON files written by APEX_AI_SuperAgent.mq5."""
        acks: List[Dict[str, Any]] = []
        for f in sorted(self.acks_dir.glob("ack_*.json")):
            try:
                acks.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("Malformed ack file %s: %s", f, exc)
        return acks
