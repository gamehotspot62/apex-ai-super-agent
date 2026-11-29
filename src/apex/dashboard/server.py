"""Phase XIII: Real-Time APEX Market Intelligence Dashboard (FastAPI + Interactive Live UI).

Displays per target asset (XAUUSD, BTCUSD, USOIL):
- Current price, spread, market structure, H4/H1 bias, M15/M5 conditions
- Current market regime, calibrated Bullish/Bearish/Range probabilities
- Expected move, forecast horizon, confidence, R:R, entry/invalidation/target zones
- Leading feature alerts & top influential model features ("Why this signal?")
- Signal development stage (Stages 1–6 / ABSTAINED)
- Operating mode indicator, emergency kill switch, model & data health, signal audit history
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from apex.agents.multi_agent import SupervisoryMasterIntelligenceAgent
from apex.core.config import ApexConfig
from apex.core.types import OperatingMode
from apex.data.acquisition import HistoricalDataPipeline
from apex.models.trainer import AssetModelBundle
from apex.mt5.bridge import ExnessMT5Bridge
from apex.regime.engine import MarketRegimeEngine
from apex.risk.manager import PortfolioState, RiskManager
from apex.signals.engine import ImmutableSignalLedger


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>APEX — Adaptive Predictive Execution & Market Intelligence</title>
<style>
  :root {
    --bg: #0b101b; --card: #121a2b; --border: #23304a; --text: #e6edf7;
    --muted: #8fa3bf; --bull: #10b981; --bear: #ef4444; --warn: #f59e0b; --accent: #38bdf8;
  }
  body { margin:0; font-family: 'Segoe UI', system-ui, sans-serif; background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:14px 24px; background:#0f172a; border-bottom:1px solid var(--border); }
  .brand { font-size:1.25rem; font-weight:700; letter-spacing:0.06em; color:var(--accent); }
  .pill { padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; background:#1e293b; border:1px solid var(--border); margin-left:8px; }
  .pill.safe { border-color:var(--bull); color:var(--bull); }
  .pill.danger { border-color:var(--bear); color:var(--bear); background:#3b1219; }
  .controls button { background:#1e293b; color:var(--text); border:1px solid var(--border); padding:7px 14px; border-radius:6px; cursor:pointer; margin-left:8px; font-weight:600; }
  .controls button.kill { background:#7f1d1d; border-color:#ef4444; color:#fecaca; }
  main { padding:20px 24px; max-width:1520px; margin:0 auto; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; }
  .card-head { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:12px; border-bottom:1px solid #1d283d; padding-bottom:8px; }
  .sym { font-size:1.3rem; font-weight:700; }
  .price { font-size:1.2rem; font-family:Consolas,monospace; color:var(--accent); }
  .prob-bar { display:flex; height:12px; border-radius:6px; overflow:hidden; margin:10px 0; background:#1e293b; }
  .pb-bull { background:var(--bull); } .pb-range { background:#64748b; } .pb-bear { background:var(--bear); }
  .kv-grid { display:grid; grid-template-columns: 1fr 1fr; gap:6px 14px; font-size:0.86rem; margin-top:10px; }
  .kv span:first-child { color:var(--muted); }
  .kv span:last-child { float:right; font-family:Consolas,monospace; font-weight:600; }
  .badge { display:inline-block; padding:3px 8px; border-radius:4px; font-size:0.75rem; font-weight:700; }
  .b-bull { background:#064e3b; color:#6ee7b7; } .b-bear { background:#7f1d1d; color:#fca5a5; } .b-neu { background:#334155; color:#cbd5e1; }
  .section-title { font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:14px 0 6px; }
  table { width:100%; border-collapse:collapse; font-size:0.82rem; }
  th, td { text-align:left; padding:5px 6px; border-bottom:1px solid #1d283d; }
  th { color:var(--muted); font-weight:600; }
  .alert-tag { display:inline-block; background:#3b270b; color:#fcd34d; border:1px solid #92400e; padding:2px 7px; border-radius:4px; font-size:0.74rem; margin:2px 4px 2px 0; }
  .audit-card { margin-top:20px; }
</style>
</head>
<body>
<header>
  <div>
    <span class="brand">APEX AI SUPER AGENT</span>
    <span id="mode-pill" class="pill safe">MODE: INTELLIGENCE</span>
    <span id="kill-pill" class="pill">KILL SWITCH: OFF</span>
    <span id="ts-pill" class="pill">SYNCING...</span>
  </div>
  <div class="controls">
    <button onclick="refreshAll()">Refresh Intelligence</button>
    <button class="kill" onclick="toggleKillSwitch()">Toggle Emergency Kill Switch</button>
  </div>
</header>
<main>
  <div id="asset-grid" class="grid">Loading APEX predictive intelligence...</div>
  <div class="card audit-card">
    <div class="section-title" style="margin-top:0">Immutable Signal Audit Ledger (Latest Timestamped Records)</div>
    <table id="audit-table">
      <thead><tr><th>UTC Time</th><th>Asset</th><th>Stage</th><th>Direction</th><th>P(Bull)</th><th>P(Bear)</th><th>Regime</th><th>Decision</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</main>
<script>
async function refreshAll() {
  const res = await fetch('/api/intelligence/latest');
  const data = await res.json();
  document.getElementById('mode-pill').textContent = 'MODE: ' + data.operating_mode;
  const kp = document.getElementById('kill-pill');
  kp.textContent = 'KILL SWITCH: ' + (data.kill_switch_active ? 'ENGAGED' : 'OFF');
  kp.className = 'pill ' + (data.kill_switch_active ? 'danger' : 'safe');
  document.getElementById('ts-pill').textContent = 'UTC: ' + data.timestamp_utc.slice(0,19);

  const grid = document.getElementById('asset-grid');
  grid.innerHTML = '';
  for (const sym of Object.keys(data.assets)) {
    const e = data.assets[sym];
    const dirCls = e.direction === 'BULLISH' ? 'b-bull' : (e.direction === 'BEARISH' ? 'b-bear' : 'b-neu');
    const pb = (e.prediction.prob_bullish * 100).toFixed(1);
    const pr = (e.prediction.prob_range * 100).toFixed(1);
    const pbe = (e.prediction.prob_bearish * 100).toFixed(1);
    const featRows = (e.prediction.top_features || []).map(f =>
      `<tr><td><code>${f.feature}</code></td><td>${f.value}</td><td>${f.z_score >= 0 ? '+' : ''}${f.z_score}</td><td>${f.influence_score}</td></tr>`
    ).join('');
    const alertTags = (e.leading_feature_alerts || []).map(a => `<span class="alert-tag">${a}</span>`).join('') || '<span style="color:#64748b">No extreme leading alerts</span>';

    grid.innerHTML += `
      <div class="card">
        <div class="card-head">
          <div><span class="sym">${e.symbol}</span> <small style="color:#8fa3bf">(${e.broker_symbol} · ${e.timeframe})</small></div>
          <div class="price">${e.current_price}</div>
        </div>
        <div>
          <span class="badge ${dirCls}">${e.direction}</span>
          <span class="badge b-neu">${e.stage}</span>
          <span class="badge b-neu">${e.regime.regime}</span>
        </div>
        <div class="prob-bar" title="Bull ${pb}% | Range ${pr}% | Bear ${pbe}%">
          <div class="pb-bull" style="width:${pb}%"></div>
          <div class="pb-range" style="width:${pr}%"></div>
          <div class="pb-bear" style="width:${pbe}%"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:0.8rem">
          <span style="color:var(--bull)">Bullish ${pb}%</span>
          <span style="color:#94a3b8">Range ${pr}%</span>
          <span style="color:var(--bear)">Bearish ${pbe}%</span>
        </div>
        <div class="kv-grid">
          <div class="kv"><span>H4 / H1 Bias</span><span>${e.structure.h4_bias} / ${e.structure.h1_bias}</span></div>
          <div class="kv"><span>Structure Event</span><span>${e.structure.last_structure_event}</span></div>
          <div class="kv"><span>Expected Move (ATR)</span><span>${e.prediction.expected_move_atr}x (${e.prediction.expected_move_price})</span></div>
          <div class="kv"><span>Est. Reward:Risk</span><span>${e.prediction.estimated_rr}:1</span></div>
          <div class="kv"><span>Entry Zone</span><span>${e.entry_zone_low} – ${e.entry_zone_high}</span></div>
          <div class="kv"><span>Invalidation (SL)</span><span>${e.invalidation_level}</span></div>
          <div class="kv"><span>Target 1 / Target 2</span><span>${e.target_zone_1} / ${e.target_zone_2}</span></div>
          <div class="kv"><span>Spread / Risk Lots</span><span>${e.current_spread_points} pts / ${e.risk.recommended_lots}</span></div>
          <div class="kv"><span>Vol Percentile</span><span>${e.regime.volatility_percentile}%</span></div>
          <div class="kv"><span>Model Agreement</span><span>${(e.prediction.model_agreement*100).toFixed(0)}%</span></div>
        </div>
        <div class="section-title">Leading Feature Surveillance Alerts</div>
        <div>${alertTags}</div>
        <div class="section-title">Top Influential Predictive Features (Explainability)</div>
        <table><thead><tr><th>Feature</th><th>Value</th><th>Z-Score</th><th>Influence</th></tr></thead><tbody>${featRows}</tbody></table>
        <div style="margin-top:10px;font-size:0.78rem;color:#94a3b8"><strong>Supervisory Decision:</strong> ${e.supervisory_decision} — ${e.supervisory_rationale}</div>
      </div>`;
  }

  const aRes = await fetch('/api/audit/recent?limit=12');
  const aData = await aRes.json();
  const tbody = document.querySelector('#audit-table tbody');
  tbody.innerHTML = aData.signals.map(s =>
    `<tr><td>${s.timestamp_utc.slice(0,19)}</td><td>${s.symbol}</td><td>${s.stage}</td><td>${s.direction}</td><td>${(s.prediction.prob_bullish*100).toFixed(1)}%</td><td>${(s.prediction.prob_bearish*100).toFixed(1)}%</td><td>${s.regime.regime}</td><td>${s.supervisory_decision}</td></tr>`
  ).join('');
}

async function toggleKillSwitch() {
  await fetch('/api/control/kill-switch/toggle', { method: 'POST' });
  await refreshAll();
}

refreshAll();
setInterval(refreshAll, 15000);
</script>
</body>
</html>
"""


def create_dashboard_app(config: Optional[ApexConfig] = None) -> FastAPI:
    cfg = config or ApexConfig()
    app = FastAPI(title="APEX AI Super Agent Dashboard", version="1.0.0")
    data_pipe = HistoricalDataPipeline(cfg)
    risk_mgr = RiskManager(cfg)
    ledger = ImmutableSignalLedger(cfg.path("audit_db_path"))
    bridge = ExnessMT5Bridge(cfg)

    def _load_master() -> SupervisoryMasterIntelligenceAgent:
        bundles: Dict[str, AssetModelBundle] = {}
        regimes: Dict[str, MarketRegimeEngine] = {}
        models_dir = cfg.path("models_dir")
        for sym in cfg.enabled_assets:
            tf = cfg.get_asset(sym).get("modeling", {}).get("primary_timeframe", "H1")
            bundles[sym] = AssetModelBundle.load(models_dir, sym, tf)
            reg_path = models_dir / sym / f"{sym}_{tf}_regime.joblib"
            regimes[sym] = joblib.load(reg_path) if reg_path.exists() else MarketRegimeEngine()
        return SupervisoryMasterIntelligenceAgent(
            config=cfg,
            bundles=bundles,
            regime_engines=regimes,
            risk_manager=risk_mgr,
            ledger=ledger,
            mt5_bridge=bridge,
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "operating_mode": cfg.operating_mode.value,
            "kill_switch_active": risk_mgr.kill_switch_active,
            "mt5_connected": bridge.connected,
            "enabled_assets": cfg.enabled_assets,
        }

    @app.get("/api/intelligence/latest")
    def latest_intelligence() -> Dict[str, Any]:
        try:
            master = _load_master()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"Trained models not yet built: {exc}")

        out_assets: Dict[str, Any] = {}
        portfolio = bridge.get_portfolio_state() if bridge.connected else PortfolioState()
        for sym in cfg.enabled_assets:
            tf = cfg.get_asset(sym).get("modeling", {}).get("primary_timeframe", "H1")
            df = data_pipe.load_dataset(sym, tf).tail(500)
            cross = data_pipe.load_cross_assets(sym)
            htf = data_pipe.load_dataset(sym, "H4").tail(200)
            env = master.run_cycle(
                symbol=sym,
                raw_df=df,
                timeframe=tf,
                cross_assets=cross,
                higher_tf_df=htf,
                portfolio=portfolio,
                broker_symbol=bridge.resolve_broker_symbol(sym),
            )
            out_assets[sym] = env.model_dump()

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "operating_mode": cfg.operating_mode.value,
            "kill_switch_active": risk_mgr.kill_switch_active,
            "assets": out_assets,
        }

    @app.get("/api/audit/recent")
    def audit_recent(limit: int = 25, symbol: Optional[str] = None) -> Dict[str, Any]:
        return {"signals": ledger.recent_signals(limit=limit, symbol=symbol)}

    @app.get("/api/reports/empirical")
    def empirical_reports() -> Dict[str, Any]:
        p = cfg.path("reports_dir") / "apex_empirical_results.json"
        if not p.exists():
            return {"status": "not_generated"}
        return json.loads(p.read_text(encoding="utf-8"))

    @app.post("/api/control/kill-switch/toggle")
    def toggle_kill_switch() -> Dict[str, Any]:
        if risk_mgr.kill_switch_active:
            risk_mgr.reset_kill_switch()
        else:
            risk_mgr.activate_kill_switch("Dashboard toggle")
        return {"kill_switch_active": risk_mgr.kill_switch_active}

    return app
