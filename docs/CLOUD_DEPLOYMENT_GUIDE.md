# APEX — Cloud Deployment & Exness MT5 Integration Guide

## 1. Cloud Architecture Overview

Moving APEX to the cloud decouples the **24/7 Python Intelligence Brain** (Linux container) from the **Exness MetaTrader 5 Execution Terminal**:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    CLOUD CONTAINER (Linux / Docker)                     │
│  Render.com · Fly.io · Google Cloud Run · Railway · AWS ECS · Cloud VM │
│                                                                         │
│  • Background Scheduler (Binance Spot/Perp/Funding + Yahoo Cross-Asset) │
│  • 12-Agent Quantitative Core + v2 Meta-Labeling & Regime Engine        │
│  • Immutable SQLite Audit Ledger (Persistent Volume /app/data)          │
│  • Real-Time Web Dashboard (https://<your-cloud-url>/)                  │
│  • Authenticated REST API (X-APEX-API-Key):                             │
│      GET  /api/v1/cloud/health                                          │
│      GET  /api/v1/cloud/signal/{XAUUSD|BTCUSD|USOIL}                    │
│      POST /api/v1/cloud/ack  (EA telemetry + execution acks)            │
└───────────────────────────────▲─────────────────────────────────────────┘
                                │ HTTPS (MT5 Native WebRequest)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│       Exness MetaTrader 5 Terminal (Windows PC or MT5 VPS)              │
│  • APEX_AI_SuperAgent.ex5 (v2.00 — TRANSPORT_CLOUD_HTTP)                │
│  • Polls /api/v1/cloud/signal/{CANONICAL} every 5 seconds               │
│  • Enforces independent <5% DD RiskGuard, Break-Even & ATR Trailing     │
│  • Posts live equity, spread, open positions & fill ACKs back to cloud  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Deployment Options (Pick Any One)

### Option A: Render.com (1-Click Blueprint — Easiest Managed Cloud)
1. Push `apex/` to a private GitHub repository.
2. In Render Dashboard → **New** → **Blueprint** → select your repository (auto-detects `render.yaml`).
3. Render automatically builds `Dockerfile`, generates a cryptographically strong `APEX_API_KEY`, attaches a 2 GB persistent disk at `/app/data`, and deploys HTTPS at `https://apex-ai-super-agent.onrender.com`.

### Option B: Fly.io (Low-Latency Global Cloud Near Exness Frankfurt)
```bash
fly launch --no-deploy
fly secrets set APEX_API_KEY="YOUR_STRONG_RANDOM_SECRET"
fly volumes create apex_data --size 2 --region fra
fly deploy
```

### Option C: Google Cloud Run (Serverless Container Cloud)
```powershell
.\deploy\cloudrun_deploy.ps1 -ProjectId "your-gcp-project" -Region "europe-west3" -ApiKey "YOUR_STRONG_RANDOM_SECRET"
```

### Option D: Railway.app
1. Create a new Railway project from your GitHub repo (`deploy/railway.json` + `Dockerfile` auto-detected).
2. Set environment variables: `APEX_API_KEY`, `APEX_OPERATING_MODE=INTELLIGENCE`, `APEX_CLOUD_POLL_SECONDS=300`.

### Option E: Any Linux Cloud VM (AWS EC2 / DigitalOcean / Hetzner / Azure VM) via Docker Compose
```bash
export APEX_API_KEY="YOUR_STRONG_RANDOM_SECRET"
docker compose up -d --build
curl http://127.0.0.1:8787/api/v1/cloud/health
```

---

## 3. Connecting Exness MetaTrader 5 (`APEX_AI_SuperAgent.ex5`) to Your Cloud URL

1. In MetaTrader 5, open **Tools → Options → Expert Advisors**.
2. Check **Allow WebRequest for listed URL:** and add your exact cloud base URL (e.g., `https://apex-ai-super-agent.onrender.com`).
3. Copy the compiled `mql5\Experts\APEX_AI_SuperAgent.ex5` (v2.00) into your MT5 `MQL5\Experts\APEX\` folder and attach it to `XAUUSDm`, `BTCUSDm`, and `USOILm` (`H1`).
4. Set the EA inputs:
   - `InpTransportMode = TRANSPORT_CLOUD_HTTP`
   - `InpCloudApiUrl = "https://your-deployed-apex-url"`
   - `InpCloudApiKey = "<your APEX_API_KEY>"`
   - `InpOperatingMode = MODE_INTELLIGENCE` *(default safe mode; switch to Demo Semi-Auto/Auto only after verifying live HUD & signal audit)*
   - `InpMaxDrawdownPct = 4.50`, `InpRiskPerTradePct = 0.30` *(hard <5% drawdown guardrail)*

---

## 4. Security & Reliability Checklist
- **Never commit `APEX_API_KEY` to git.** Always inject via cloud secrets manager.
- **Keep `APEX_OPERATING_MODE=INTELLIGENCE`** and `InpRequireDemoAccount=true` until at least 4–8 weeks of live Exness Demo telemetry confirm realistic fills, spreads, and drawdown behavior.
- **Healthchecks:** All cloud manifests monitor `/api/v1/cloud/health` every 30s and auto-restart on failure.
