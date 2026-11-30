"""APEX GitHub Cloud Live Runner (Executed every 15 min by GitHub Actions).

Fetches live public exchange data (Binance Spot/Perp/Funding + Yahoo Finance Futures/Cross-Assets),
runs all 12 APEX AI Super Agents + v2 Meta-Labeling & Regime Engine, and writes static JSON feeds
into `cloud_live/` served globally via GitHub Pages (https://gamehotspot62.github.io/apex-ai-super-agent/cloud_live/).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apex.cloud.service import CloudIntelligenceService
from apex.core.config import ApexConfig
from apex.core.logging_setup import setup_logging


def send_optional_telegram_alert(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception:
        pass


def main() -> None:
    cfg = ApexConfig(ROOT)
    logger = setup_logging(cfg.path("logs_dir"))
    svc = CloudIntelligenceService(cfg)

    logger.info("Starting APEX GitHub Cloud live inference cycle...")
    envelopes = svc.run_refresh_cycle(fetch_live=True)

    out_dir = ROOT / "cloud_live"
    out_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    # 1. Write individual flat MQL5-compatible signal files for WebRequest GET
    alert_lines: List[str] = []
    for sym, flat_sig in svc.latest_flat_signals.items():
        (out_dir / f"signal_{sym}.json").write_text(
            json.dumps(flat_sig, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if flat_sig.get("direction") in ("BULLISH", "BEARISH") and flat_sig.get("stage") in (
            "STAGE_3_HIGH_PROB_SIGNAL",
            "STAGE_4_TRADE_READINESS",
            "STAGE_5_AUTHORIZED_EXECUTION",
        ):
            alert_lines.append(
                f"*{sym}* `{flat_sig['direction']}` | {flat_sig['stage']} | "
                f"P(B)={flat_sig['prob_bullish']*100:.1f}% P(S)={flat_sig['prob_bearish']*100:.1f}% | "
                f"Meta={flat_sig['meta_prob']*100:.1f}% | VolExp={flat_sig['vol_exp_prob']*100:.1f}% | "
                f"Px={flat_sig['current_price']} SL={flat_sig['stop_loss']} TP={flat_sig['take_profit']}"
            )

    # 2. Load empirical v2 summary if present
    v2_path = cfg.path("reports_dir") / "apex_v2_meta_validation.json"
    v2_summary = json.loads(v2_path.read_text(encoding="utf-8")) if v2_path.exists() else {}

    # 3. Write combined dashboard payload (`cloud_live/latest.json`)
    latest_payload: Dict[str, Any] = {
        "service": "APEX_GITHUB_CLOUD",
        "timestamp_utc": now_utc,
        "operating_mode": cfg.operating_mode.value,
        "assets": envelopes,
        "flat_signals": svc.latest_flat_signals,
        "v2_validation_summary": {
            sym: {
                "holdout_pf": r["untouched_holdout_backtest"]["profit_factor"],
                "holdout_max_dd_pct": r["untouched_holdout_backtest"]["max_drawdown_pct"],
                "holdout_win_rate": r["untouched_holdout_backtest"]["win_rate"],
                "holdout_net_return_pct": r["untouched_holdout_backtest"]["net_return_pct"],
                "holdout_trades": r["untouched_holdout_backtest"]["total_trades"],
            }
            for sym, r in v2_summary.items()
        },
    }
    (out_dir / "latest.json").write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")

    # 4. Write cloud health probe (`cloud_live/health.json`)
    health_payload = {
        "status": "ok",
        "platform": "github-cloud-actions-pages",
        "timestamp_utc": now_utc,
        "operating_mode": cfg.operating_mode.value,
        "assets_updated": list(svc.latest_flat_signals.keys()),
    }
    (out_dir / "health.json").write_text(json.dumps(health_payload, indent=2), encoding="utf-8")

    # 5. Append rolling signal history (last 120 entries, append-only newest-first)
    hist_path = out_dir / "history.json"
    history: List[Dict[str, Any]] = []
    if hist_path.exists():
        try:
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    for sym, flat_sig in svc.latest_flat_signals.items():
        history.insert(
            0,
            {
                "timestamp_utc": flat_sig["timestamp_utc"],
                "symbol": sym,
                "stage": flat_sig["stage"],
                "direction": flat_sig["direction"],
                "current_price": flat_sig["current_price"],
                "prob_bullish": flat_sig["prob_bullish"],
                "prob_bearish": flat_sig["prob_bearish"],
                "meta_prob": flat_sig["meta_prob"],
                "vol_exp_prob": flat_sig["vol_exp_prob"],
                "regime": flat_sig["regime"],
                "supervisory_decision": flat_sig["supervisory_decision"],
            },
        )
    history = history[:120]
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    if alert_lines:
        send_optional_telegram_alert("🚀 *APEX GitHub Cloud Signal Update*\n" + "\n".join(alert_lines))
    elif os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        summary_lines = [
            f"• *{sym}*: `{s['direction']}` | `{s['stage']}` | Px={s['current_price']} | "
            f"P(B)={s['prob_bullish']*100:.1f}% P(S)={s['prob_bearish']*100:.1f}% | "
            f"Meta={s['meta_prob']*100:.1f}% | VolExp={s['vol_exp_prob']*100:.1f}% | {s['regime']}"
            for sym, s in svc.latest_flat_signals.items()
        ]
        send_optional_telegram_alert(
            "✅ *APEX GitHub Cloud Connected & Active*\n"
            + "\n".join(summary_lines)
            + "\n\nDashboard: https://gamehotspot62.github.io/apex-ai-super-agent/"
        )

    logger.info("APEX GitHub Cloud live signals published to %s (%d assets)", out_dir, len(svc.latest_flat_signals))


if __name__ == "__main__":
    main()
