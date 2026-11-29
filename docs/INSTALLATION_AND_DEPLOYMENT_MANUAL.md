# APEX — Windows & VPS Installation and Deployment Manual

## 1. System Requirements

- **Operating System:** Windows 10 / Windows 11 (64-bit) or Windows Server 2019/2022 VPS
- **CPU:** Standard 4+ core x64 CPU (no dedicated GPU required; all production models are CPU-optimized)
- **RAM:** 8 GB minimum (16 GB recommended)
- **Software:**
  - Python 3.10+
  - MetaTrader 5 (64-bit) installed with an **Exness Demo Account** (default safety lock)

---

## 2. Step-by-Step Installation (Local Windows PC)

1. **Extract or open the project folder:**
   `C:\Users\Lenovo\.gemini\antigravity\scratch\apex`
2. **Run the automated installer from PowerShell:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
   ```
   This script automatically:
   - Creates a dedicated `.venv` virtual environment and installs `requirements.txt`.
   - Scaffolds `config\.env` from `config\.env.example` (no hardcoded credentials).
   - Creates the atomic MT5 bridge folder at `%APPDATA%\MetaQuotes\Terminal\Common\Files\APEX\`.
   - Copies the compiled `APEX_AI_SuperAgent.ex5` and source `.mq5`/`.mqh` files into your local MT5 `MQL5\Experts\APEX\` and `MQL5\Include\` directories.
3. **Configure optional environment variables (`config\.env`):**
   - Keep `APEX_OPERATING_MODE=INTELLIGENCE` until forward demo validation is completed.
   - If you run MT5 logged in manually, you do **not** need to enter `APEX_MT5_PASSWORD` — Python's `MetaTrader5` API auto-attaches to the running terminal.

---

## 3. Attaching the MQL5 Expert Advisor in Exness MetaTrader 5

1. Open **MetaTrader 5** and sign into your **Exness Demo** account (`Exness-MT5Trial*`).
2. Press `Ctrl+N` (Navigator) → Right-click **Expert Advisors** → **Refresh**.
3. Open clean `H1` charts for your broker's suffixed symbols (e.g., `XAUUSDm`, `BTCUSDm`, `USOILm`).
   - `APEX_AI_SuperAgent` automatically strips Exness suffixes (`m`, `c`, `r`, `z`) to match the canonical Python signal feed (`XAUUSD`, `BTCUSD`, `USOIL`).
4. Drag `APEX\APEX_AI_SuperAgent` onto each chart:
   - Verify `InpOperatingMode = MODE_INTELLIGENCE` (default).
   - Verify `InpRequireDemoAccount = true`.
   - Enable **Allow Algo Trading** only when you are ready to test `MODE_SEMI_AUTOMATED` or `MODE_FULLY_AUTOMATED` on **Demo**.

---

## 4. Starting, Monitoring, and Stopping APEX

- **Start Dashboard + Live Multi-Agent Engine:**
  ```powershell
  .\scripts\start_apex.ps1
  ```
- **Open the Real-Time Intelligence Dashboard:**
  Navigate to [http://127.0.0.1:8787](http://127.0.0.1:8787) in your browser.
- **Emergency Kill Switch:**
  Click **Toggle Emergency Kill Switch** on the dashboard OR set `InpEmergencyKillSwitch = true` in the MQL5 EA inputs.
- **Stop Cleanly:**
  ```powershell
  .\scripts\stop_apex.ps1
  ```
- **Backup Data, Models, and Audit Ledger:**
  ```powershell
  .\scripts\backup_apex.ps1
  ```

---

## 5. 24/7 Windows VPS Deployment Option

For uninterrupted operation (especially for 24/7 `BTCUSD` and London/NY overlaps when your personal PC is off):

1. Provision a Windows Server 2022 VPS (4 vCPU, 8 GB RAM) geographically close to Exness MT5 servers (e.g., Amsterdam, Frankfurt, or Singapore depending on your Exness server ping).
2. Install MetaTrader 5 and Python 3.10+, copy the APEX folder, and run `.\scripts\install_windows.ps1`.
3. Register `scripts\start_apex.ps1` as a Windows **Task Scheduler** task triggered *At startup* with automatic restart on failure every 1 minute.
4. Schedule `scripts\backup_apex.ps1` weekly via Task Scheduler and restrict dashboard port `8787` to `127.0.0.1` (access remotely via RDP or SSH tunnel only — never expose port `8787` directly to the public internet).

---

## 6. Free vs. Paid Data Source Transparency

- **Included Free Reliable Sources:**
  - COMEX Gold (`GC=F`), NYMEX WTI (`CL=F`), ICE Brent (`BZ=F`), Silver (`SI=F`), Natural Gas (`NG=F`), DXY (`DX-Y.NYB`), US 10Y (`^TNX`), TIPS ETF (`TIP`), VIX (`^VIX`), Nasdaq (`^IXIC`), Energy ETF (`XLE`) via Yahoo Finance public endpoints.
  - Binance Spot + USDT-M Perpetual Futures OHLCV, Taker Buy Order Flow, Spot-Perp Basis, and 8-Hour Funding Rates via Binance public API.
  - Live Exness CFD prices, spreads, contract specifications, and broker tick volume via local MT5 terminal.
- **Optional Paid Subscriptions (for Institutional Upgrade Only):**
  - Tick-level L2/L3 CME futures order book (Databento / CME Market Data) for true institutional Gold/WTI order-flow imbalance.
  - Real-time economic calendar consensus/surprise API (TradingEconomics / Bloomberg / Refinitiv) and real-time crypto liquidation feeds (Coinglass / Amberdata).
