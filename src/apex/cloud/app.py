"""Unified Cloud ASGI Application for APEX (Docker / Cloud Run / Render / Fly.io / Railway).

Start with:
    uvicorn apex.cloud.app:app --host 0.0.0.0 --port 8787
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from apex.cloud.service import CloudIntelligenceService, verify_api_key
from apex.core.config import ApexConfig
from apex.core.logging_setup import setup_logging
from apex.dashboard.server import DASHBOARD_HTML


class CloudAckPayload(BaseModel):
    signal_id: str
    canonical_symbol: str
    broker_symbol: str
    status: str
    detail: str = ""
    ticket: int = 0
    lots: float = 0.0
    equity_usd: float = 0.0
    spread_points: float = 0.0
    open_positions_total: Optional[int] = None


def _require_api_key(x_apex_api_key: Optional[str] = Header(default=None, alias="X-APEX-API-Key")) -> None:
    if not verify_api_key(x_apex_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-APEX-API-Key header")


def create_cloud_app(config: Optional[ApexConfig] = None, enable_scheduler: bool = True) -> FastAPI:
    cfg = config or ApexConfig()
    setup_logging(cfg.path("logs_dir"))
    service = CloudIntelligenceService(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_scheduler and os.getenv("APEX_DISABLE_BG_SCHEDULER", "0") != "1":
            poll_sec = int(os.getenv("APEX_CLOUD_POLL_SECONDS", "300"))
            await service.start_background_loop(interval_seconds=poll_sec)
        yield
        service.stop_background_loop()

    app = FastAPI(
        title="APEX Cloud Intelligence & MT5 Bridge API",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/api/health")
    @app.get("/api/v1/cloud/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "deployment": "cloud",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "last_refresh_utc": service.last_refresh_utc,
            "operating_mode": cfg.operating_mode.value,
            "kill_switch_active": service.risk_mgr.kill_switch_active,
            "enabled_assets": cfg.enabled_assets,
            "api_key_enforced": bool(os.getenv("APEX_API_KEY", "").strip()),
            "broker_telemetry": service.broker_telemetry,
        }

    @app.get("/api/intelligence/latest")
    def latest_intelligence() -> Dict[str, Any]:
        if not service.latest_envelopes:
            service.run_refresh_cycle(fetch_live=False)
        return {
            "timestamp_utc": service.last_refresh_utc or datetime.now(timezone.utc).isoformat(),
            "operating_mode": cfg.operating_mode.value,
            "kill_switch_active": service.risk_mgr.kill_switch_active,
            "assets": {sym: env.model_dump() for sym, env in service.latest_envelopes.items()},
        }

    @app.get("/api/v1/cloud/signal/{canonical_symbol}", dependencies=[Depends(_require_api_key)])
    def get_mt5_cloud_signal(canonical_symbol: str) -> Dict[str, Any]:
        sym = canonical_symbol.upper()
        if sym not in cfg.enabled_assets:
            raise HTTPException(status_code=404, detail=f"Unsupported canonical symbol: {sym}")
        if sym not in service.latest_flat_signals:
            service.run_refresh_cycle(fetch_live=False)
        payload = dict(service.latest_flat_signals[sym])
        # Refresh epoch_utc on serve if cached signal is still valid, preserving original signal_id
        payload["served_utc"] = datetime.now(timezone.utc).isoformat()
        return payload

    @app.post("/api/v1/cloud/ack", dependencies=[Depends(_require_api_key)])
    def post_mt5_cloud_ack(ack: CloudAckPayload) -> Dict[str, Any]:
        saved = service.record_cloud_ack(ack.model_dump())
        return {"accepted": True, "record": saved}

    @app.get("/api/v1/cloud/acks", dependencies=[Depends(_require_api_key)])
    def get_cloud_acks() -> Dict[str, Any]:
        return {"acks": service.acks_history}

    @app.post("/api/v1/cloud/refresh", dependencies=[Depends(_require_api_key)])
    def force_cloud_refresh(fetch_live: bool = True) -> Dict[str, Any]:
        res = service.run_refresh_cycle(fetch_live=fetch_live)
        return {"refreshed": True, "timestamp_utc": service.last_refresh_utc, "assets": list(res.keys())}

    @app.get("/api/audit/recent")
    def audit_recent(limit: int = 25, symbol: Optional[str] = None) -> Dict[str, Any]:
        return {"signals": service.ledger.recent_signals(limit=limit, symbol=symbol)}

    @app.get("/api/reports/empirical")
    def empirical_reports() -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, fname in [("v1", "apex_empirical_results.json"), ("v2_meta", "apex_v2_meta_validation.json")]:
            p = cfg.path("reports_dir") / fname
            if p.exists():
                out[key] = json.loads(p.read_text(encoding="utf-8"))
        return out

    @app.post("/api/control/kill-switch/toggle", dependencies=[Depends(_require_api_key)])
    def toggle_kill_switch() -> Dict[str, Any]:
        if service.risk_mgr.kill_switch_active:
            service.risk_mgr.reset_kill_switch()
        else:
            service.risk_mgr.activate_kill_switch("Cloud API kill-switch toggle")
        # Immediately invalidate cached execute_authorized flags
        for sig in service.latest_flat_signals.values():
            if service.risk_mgr.kill_switch_active:
                sig["execute_authorized"] = False
                sig["supervisory_decision"] = "KILL_SWITCH_HALTED"
        return {"kill_switch_active": service.risk_mgr.kill_switch_active}

    return app


app = create_cloud_app()
