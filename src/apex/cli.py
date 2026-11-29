"""Unified CLI entrypoint for APEX operations."""

from __future__ import annotations

import argparse
import json
import time
import joblib
import uvicorn

from apex.agents.multi_agent import SupervisoryMasterIntelligenceAgent
from apex.core.config import ApexConfig
from apex.core.logging_setup import setup_logging
from apex.data.acquisition import HistoricalDataPipeline
from apex.dashboard.server import create_dashboard_app
from apex.models.trainer import AssetModelBundle
from apex.mt5.bridge import ExnessMT5Bridge
from apex.regime.engine import MarketRegimeEngine
from apex.risk.manager import PortfolioState, RiskManager
from apex.signals.engine import ImmutableSignalLedger


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX AI Super Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("acquire", help="Acquire & validate historical data for XAUUSD, BTCUSD, USOIL")
    sub.add_parser("dashboard", help="Launch real-time local intelligence dashboard")
    p_live = sub.add_parser("live", help="Run continuous intelligence & MT5 bridge polling loop")
    p_live.add_argument("--interval", type=int, default=60, help="Polling interval in seconds")
    p_live.add_argument("--once", action="store_true", help="Run a single inference cycle and exit")
    sub.add_parser("status", help="Inspect config, trained models, and MT5 connectivity")

    args = parser.parse_args()
    cfg = ApexConfig()
    logger = setup_logging(cfg.path("logs_dir"))

    if args.command == "acquire":
        res = HistoricalDataPipeline(cfg).acquire_all()
        print(json.dumps({"datasets": res["datasets"], "summary_path": res["summary_path"]}, indent=2))
    elif args.command == "dashboard":
        app = create_dashboard_app(cfg)
        dcfg = cfg.global_cfg.get("dashboard", {})
        uvicorn.run(app, host=dcfg.get("host", "127.0.0.1"), port=int(dcfg.get("port", 8787)))
    elif args.command == "status":
        bridge = ExnessMT5Bridge(cfg)
        connected = bridge.connect()
        models_dir = cfg.path("models_dir")
        status = {
            "operating_mode": cfg.operating_mode.value,
            "mt5_connected": connected,
            "symbol_map": bridge.symbol_map,
            "bridge_dir": str(bridge.bridge_dir),
            "models_present": {
                s: (models_dir / s / f"{s}_H1_champion.joblib").exists() for s in cfg.enabled_assets
            },
        }
        bridge.disconnect()
        print(json.dumps(status, indent=2))
    elif args.command == "live":
        bridge = ExnessMT5Bridge(cfg)
        bridge.connect()
        data_pipe = HistoricalDataPipeline(cfg)
        risk_mgr = RiskManager(cfg)
        ledger = ImmutableSignalLedger(cfg.path("audit_db_path"))
        models_dir = cfg.path("models_dir")
        bundles = {s: AssetModelBundle.load(models_dir, s, "H1") for s in cfg.enabled_assets}
        regimes = {
            s: joblib.load(models_dir / s / f"{s}_H1_regime.joblib")
            for s in cfg.enabled_assets
        }
        master = SupervisoryMasterIntelligenceAgent(cfg, bundles, regimes, risk_mgr, ledger, bridge)
        try:
            while True:
                portfolio = bridge.get_portfolio_state() if bridge.connected else PortfolioState()
                for sym in cfg.enabled_assets:
                    df = data_pipe.load_dataset(sym, "H1").tail(500)
                    cross = data_pipe.load_cross_assets(sym)
                    htf = data_pipe.load_dataset(sym, "H4").tail(200)
                    env = master.run_cycle(
                        symbol=sym,
                        raw_df=df,
                        timeframe="H1",
                        cross_assets=cross,
                        higher_tf_df=htf,
                        portfolio=portfolio,
                        broker_symbol=bridge.resolve_broker_symbol(sym),
                    )
                    logger.info(
                        "[%s] %s | %s | P(B)=%.2f%% P(S)=%.2f%% | %s",
                        sym,
                        env.stage.value,
                        env.regime.regime.value,
                        env.prediction.prob_bullish * 100,
                        env.prediction.prob_bearish * 100,
                        env.supervisory_decision,
                    )
                if args.once:
                    break
                time.sleep(args.interval)
        finally:
            bridge.disconnect()


if __name__ == "__main__":
    main()
