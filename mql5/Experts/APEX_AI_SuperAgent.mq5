//+------------------------------------------------------------------+
//|                                          APEX_AI_SuperAgent.mq5  |
//|         APEX — Adaptive Predictive Execution & Market Intel      |
//|           Exness MetaTrader 5 Expert Advisor (Cloud + Local)     |
//+------------------------------------------------------------------+
#property copyright "APEX Quantitative Intelligence"
#property version   "2.11"
#property description "APEX AI Super Agent v2.1: GitHub Cloud Pages + REST API + Local File bridge, Meta-Gate HUD, <5% DD RiskGuard."

#include <Trade\Trade.mqh>
#include "..\Include\APEX_JsonLite.mqh"
#include "..\Include\APEX_RiskGuard.mqh"
#include "..\Include\APEX_ChartVisuals.mqh"

enum ENUM_APEX_MODE
  {
   MODE_INTELLIGENCE    = 0, // Intelligence Only (Analysis & Visuals, Zero Orders)
   MODE_SEMI_AUTOMATED  = 1, // Semi-Automated (Alert & Confirmation Prompt)
   MODE_FULLY_AUTOMATED = 2  // Fully Automated (Validated Execution Under Risk Guard)
  };

enum ENUM_APEX_TRANSPORT
  {
   TRANSPORT_GITHUB_CLOUD = 0, // GitHub Cloud Pages Static JSON (Recommended — Zero Cost 24/7)
   TRANSPORT_CLOUD_HTTP   = 1, // Custom Cloud REST API (Docker / Codespaces / Render / Fly)
   TRANSPORT_LOCAL_FILE   = 2  // Local Common\Files\APEX Atomic JSON Channel
  };

input ENUM_APEX_MODE      InpOperatingMode          = MODE_INTELLIGENCE;      // Default Safe Operating Mode
input ENUM_APEX_TRANSPORT InpTransportMode          = TRANSPORT_GITHUB_CLOUD; // GitHub Cloud, REST API, or Local
input string              InpCloudApiUrl            = "https://gamehotspot62.github.io/apex-ai-super-agent/cloud_live"; // Whitelist in MT5 Options!
input string              InpCloudApiKey            = "";                     // Optional X-APEX-API-Key (for REST Cloud mode)
input int                 InpHttpTimeoutMs          = 5000;                   // Cloud WebRequest Timeout (ms)
input bool                InpRequireDemoAccount     = true;                   // Safety Lock: Require Demo Account
input bool                InpEmergencyKillSwitch    = false;                  // Master Emergency Kill Switch
input string              InpBridgeSubdir           = "APEX";                 // Local Common\Files Subfolder
input int                 InpPollIntervalSec        = 10;                     // Poll Timer (Seconds)
input int                 InpMaxSignalAgeSec        = 5400;                   // Reject Signals Older Than (Sec; 90m for H1 + GH Actions jitter)
input double              InpRiskPerTradePct        = 0.30;                 // Risk Per Trade (%) — v2 <5% DD Target
input double              InpMaxDailyLossPct        = 1.50;                 // Max Daily Loss (%)
input double              InpMaxDrawdownPct         = 4.50;                 // Hard Max Portfolio Drawdown Cap (<5%)
input double              InpMaxSpreadPoints        = 80.0;                 // Max Spread Filter (Points)
input double              InpMinMarginLevelPct      = 300.0;                // Min Free Margin Level (%)
input int                 InpMaxPositionsTotal      = 3;                    // Max Simultaneous Open Positions
input int                 InpMaxPositionsSymbol     = 1;                    // Max Positions On This Symbol
input bool                InpEnableBreakEven        = true;                 // Move SL to Break-Even at 0.85R
input double              InpBreakEvenRMult         = 0.85;                 // Break-Even Trigger R-Multiple
input bool                InpEnableAtrTrailing      = true;                 // ATR Trailing Stop
input int                 InpAtrPeriod              = 14;                   // ATR Period for Trailing
input double              InpTrailingAtrMult        = 1.00;                 // Trailing ATR Multiplier
input int                 InpDeviationPoints        = 20;                   // Max Order Slippage (Points)
input long                InpMagicNumber            = 775100;               // EA Magic Number
input bool                InpRenderChartOverlays    = true;                 // Render Clean Liquidity/Zone Lines

CTrade         g_trade;
CApexRiskGuard g_risk;
string         g_canonical_symbol = "";
string         g_last_signal_id   = "";
int            g_atr_handle       = INVALID_HANDLE;

//+------------------------------------------------------------------+
//| Strip broker-specific Exness suffixes (e.g. XAUUSDm -> XAUUSD)   |
//+------------------------------------------------------------------+
string DetectCanonicalSymbol(const string broker_sym)
  {
   string up = broker_sym;
   StringToUpper(up);
   if(StringFind(up, "XAUUSD") == 0 || StringFind(up, "GOLD") == 0)
      return "XAUUSD";
   if(StringFind(up, "BTCUSD") == 0)
      return "BTCUSD";
   if(StringFind(up, "USOIL") == 0 || StringFind(up, "WTI") == 0)
      return "USOIL";
   return up;
  }

//+------------------------------------------------------------------+
//| Fetch signal JSON from Cloud HTTPS endpoint via MT5 WebRequest   |
//+------------------------------------------------------------------+
string FetchSignalFromCloud(const string canonical)
  {
   string base = InpCloudApiUrl;
   while(StringLen(base) > 0 && StringGetCharacter(base, StringLen(base) - 1) == '/')
      base = StringSubstr(base, 0, StringLen(base) - 1);

   string url = (InpTransportMode == TRANSPORT_GITHUB_CLOUD)
      ? (base + "/signal_" + canonical + ".json")
      : (base + "/api/v1/cloud/signal/" + canonical);
   string headers = "Accept: application/json\r\n";
   if(InpTransportMode == TRANSPORT_CLOUD_HTTP && StringLen(InpCloudApiKey) > 0)
      headers += "X-APEX-API-Key: " + InpCloudApiKey + "\r\n";

   char req_body[];
   char resp_body[];
   string resp_headers = "";
   ResetLastError();
   int http_code = WebRequest("GET", url, headers, InpHttpTimeoutMs, req_body, resp_body, resp_headers);
   if(http_code == 200)
      return CharArrayToString(resp_body, 0, WHOLE_ARRAY, CP_UTF8);

   int err = GetLastError();
   if(err == 4014)
      Print("APEX Cloud WebRequest blocked (Err 4014): Add '", base, "' to MT5 Tools -> Options -> Expert Advisors -> Allow WebRequest.");
   else if(http_code != 200)
      Print("APEX Cloud GET failed: HTTP=", http_code, " Err=", err, " URL=", url);
   return "";
  }

//+------------------------------------------------------------------+
//| Post execution ACK & live telemetry to Cloud or Local File       |
//+------------------------------------------------------------------+
void WriteExecutionAck(const string sig_id, const string status, const string detail, const ulong ticket, const double lots)
  {
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   double spread_pts = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   int open_total = PositionsTotal();

   string payload = StringFormat(
      "{"
      "\"signal_id\":\"%s\","
      "\"broker_symbol\":\"%s\","
      "\"canonical_symbol\":\"%s\","
      "\"status\":\"%s\","
      "\"detail\":\"%s\","
      "\"ticket\":%I64u,"
      "\"lots\":%.2f,"
      "\"equity_usd\":%.2f,"
      "\"spread_points\":%.1f,"
      "\"open_positions_total\":%d"
      "}",
      sig_id, _Symbol, g_canonical_symbol, status, detail,
      ticket, lots, eq, spread_pts, open_total
   );

   if(InpTransportMode == TRANSPORT_CLOUD_HTTP)
     {
      string base = InpCloudApiUrl;
      while(StringLen(base) > 0 && StringGetCharacter(base, StringLen(base) - 1) == '/')
         base = StringSubstr(base, 0, StringLen(base) - 1);
      string url = base + "/api/v1/cloud/ack";
      string headers = "Content-Type: application/json\r\n";
      if(StringLen(InpCloudApiKey) > 0)
         headers += "X-APEX-API-Key: " + InpCloudApiKey + "\r\n";

      char req_body[];
      char resp_body[];
      string resp_headers = "";
      int len = StringToCharArray(payload, req_body, 0, WHOLE_ARRAY, CP_UTF8);
      if(len > 0 && req_body[len - 1] == 0)
         ArrayResize(req_body, len - 1);
      WebRequest("POST", url, headers, InpHttpTimeoutMs, req_body, resp_body, resp_headers);
     }
   else
     {
      string rel = InpBridgeSubdir + "\\acks\\ack_" + sig_id + ".json";
      ApexWriteCommonTextFile(rel, payload);
     }
  }

//+------------------------------------------------------------------+
//| Manage active positions: Break-Even (0.85R) & ATR Trailing Stop  |
//+------------------------------------------------------------------+
void ManageOpenPositions()
  {
   if(g_atr_handle == INVALID_HANDLE)
      return;
   double atr_buf[1];
   if(CopyBuffer(g_atr_handle, 0, 0, 1, atr_buf) <= 0)
      return;
   double atr = atr_buf[0];
   if(atr <= 0.0)
      return;

   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);

   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0)
         continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol)
         continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagicNumber)
         continue;

      long   pos_type = PositionGetInteger(POSITION_TYPE);
      double open_px  = PositionGetDouble(POSITION_PRICE_OPEN);
      double cur_sl   = PositionGetDouble(POSITION_SL);
      double cur_tp   = PositionGetDouble(POSITION_TP);
      double new_sl   = cur_sl;

      if(pos_type == POSITION_TYPE_BUY)
        {
         double init_r = (cur_sl > 0.0 && open_px > cur_sl) ? (open_px - cur_sl) : (1.25 * atr);
         if(InpEnableBreakEven && (bid - open_px) >= (InpBreakEvenRMult * init_r) && cur_sl < open_px)
            new_sl = NormalizeDouble(open_px + 2.0 * point, digits);
         if(InpEnableAtrTrailing && new_sl >= open_px)
           {
            double trail = NormalizeDouble(bid - InpTrailingAtrMult * atr, digits);
            if(trail > new_sl && trail < bid)
               new_sl = trail;
           }
         if(new_sl > cur_sl + point)
            g_trade.PositionModify(ticket, new_sl, cur_tp);
        }
      else if(pos_type == POSITION_TYPE_SELL)
        {
         double init_r = (cur_sl > 0.0 && cur_sl > open_px) ? (cur_sl - open_px) : (1.25 * atr);
         if(InpEnableBreakEven && (open_px - ask) >= (InpBreakEvenRMult * init_r) && (cur_sl > open_px || cur_sl == 0.0))
            new_sl = NormalizeDouble(open_px - 2.0 * point, digits);
         if(InpEnableAtrTrailing && new_sl > 0.0 && new_sl <= open_px)
           {
            double trail = NormalizeDouble(ask + InpTrailingAtrMult * atr, digits);
            if(trail < new_sl && trail > ask)
               new_sl = trail;
           }
         if(cur_sl == 0.0 || new_sl < cur_sl - point)
            g_trade.PositionModify(ticket, new_sl, cur_tp);
        }
     }
  }

//+------------------------------------------------------------------+
//| Poll signal from Cloud HTTPS API or Local Common\Files Bridge    |
//+------------------------------------------------------------------+
void ProcessBridgeSignal()
  {
   string raw = "";
   if(InpTransportMode == TRANSPORT_GITHUB_CLOUD || InpTransportMode == TRANSPORT_CLOUD_HTTP)
      raw = FetchSignalFromCloud(g_canonical_symbol);
   else
      raw = ApexReadCommonTextFile(InpBridgeSubdir + "\\signals\\signal_" + g_canonical_symbol + ".json");

   if(StringLen(raw) < 20)
      return;

   string sig_id       = ApexJsonGetString(raw, "signal_id", "");
   string mode_str     = ApexJsonGetString(raw, "operating_mode", "INTELLIGENCE");
   string stage        = ApexJsonGetString(raw, "stage", "ABSTAINED");
   string direction    = ApexJsonGetString(raw, "direction", "NEUTRAL");
   string regime       = ApexJsonGetString(raw, "regime", "UNKNOWN");
   string h4_bias      = ApexJsonGetString(raw, "h4_bias", "NEUTRAL");
   string h1_bias      = ApexJsonGetString(raw, "h1_bias", "NEUTRAL");
   string struct_evt   = ApexJsonGetString(raw, "last_structure_event", "NONE");
   string top_feat     = ApexJsonGetString(raw, "top_feature", "none");
   string sup_dec      = ApexJsonGetString(raw, "supervisory_decision", "HOLD");
   bool   exec_auth    = ApexJsonGetBool(raw, "execute_authorized", false);
   long   sig_epoch    = ApexJsonGetLong(raw, "epoch_utc", 0);
   double p_bull       = ApexJsonGetDouble(raw, "prob_bullish", 0.0);
   double p_bear       = ApexJsonGetDouble(raw, "prob_bearish", 0.0);
   double p_range      = ApexJsonGetDouble(raw, "prob_range", 1.0);
   double rr           = ApexJsonGetDouble(raw, "estimated_rr", 0.0);
   double sl_px        = ApexJsonGetDouble(raw, "stop_loss", 0.0);
   double tp_px        = ApexJsonGetDouble(raw, "take_profit", 0.0);
   double inv_lvl      = ApexJsonGetDouble(raw, "invalidation_level", 0.0);
   double rec_lots     = ApexJsonGetDouble(raw, "recommended_lots", 0.0);
   double bsl          = ApexJsonGetDouble(raw, "nearest_bsl", 0.0);
   double ssl          = ApexJsonGetDouble(raw, "nearest_ssl", 0.0);
   double pdh          = ApexJsonGetDouble(raw, "pdh", 0.0);
   double pdl          = ApexJsonGetDouble(raw, "pdl", 0.0);

   long now_epoch = (long)TimeGMT();
   bool is_stale = (sig_epoch <= 0) || ((now_epoch - sig_epoch) > InpMaxSignalAgeSec);

   if(InpRenderChartOverlays)
     {
      string transport_tag = (InpTransportMode == TRANSPORT_GITHUB_CLOUD) ? "[GH-CLOUD] " : ((InpTransportMode == TRANSPORT_CLOUD_HTTP) ? "[REST-CLOUD] " : "[LOCAL] ");
      string note = transport_tag + (is_stale ? ("STALE (" + sup_dec + ")") : sup_dec);
      ApexRenderHudAndLevels(
         g_canonical_symbol, mode_str, stage, direction, regime,
         h4_bias, h1_bias, struct_evt, p_bull, p_bear, p_range, rr,
         top_feat, bsl, ssl, pdh, pdl, inv_lvl, tp_px, note
      );
     }

   if(sig_id == "" || sig_id == g_last_signal_id || is_stale)
      return;

   g_last_signal_id = sig_id;

   if(InpOperatingMode == MODE_INTELLIGENCE)
     {
      WriteExecutionAck(sig_id, "INTELLIGENCE_ONLY", "Displayed on chart; execution disabled", 0, 0.0);
      return;
     }

   if(InpOperatingMode == MODE_SEMI_AUTOMATED)
     {
      if(direction == "BULLISH" || direction == "BEARISH")
         Alert(StringFormat("APEX SEMI-AUTO [%s]: %s | Stage=%s | P(B)=%.1f%% P(S)=%.1f%% | SL=%.2f TP=%.2f",
               _Symbol, direction, stage, p_bull*100.0, p_bear*100.0, sl_px, tp_px));
      WriteExecutionAck(sig_id, "SEMI_AUTO_ALERTED", "Alert sent for manual approval", 0, 0.0);
      return;
     }

   if(!exec_auth || (direction != "BULLISH" && direction != "BEARISH"))
     {
      WriteExecutionAck(sig_id, "NO_EXECUTION", "Not authorized (" + stage + ")", 0, 0.0);
      return;
     }

   string reject_reason = "";
   if(!g_risk.CheckPreTrade(_Symbol, reject_reason))
     {
      Print("APEX RiskGuard VETO [", sig_id, "]: ", reject_reason);
      WriteExecutionAck(sig_id, "RISK_VETOED", reject_reason, 0, 0.0);
      return;
     }

   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double entry_px = (direction == "BULLISH") ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double safe_lots = g_risk.ComputeSafeLots(_Symbol, entry_px, sl_px, rec_lots);
   if(safe_lots <= 0.0)
     {
      WriteExecutionAck(sig_id, "LOT_SIZE_REJECTED", "Safe lot size below minimum", 0, 0.0);
      return;
     }

   g_trade.SetExpertMagicNumber(InpMagicNumber);
   g_trade.SetDeviationInPoints(InpDeviationPoints);

   bool sent = false;
   if(direction == "BULLISH")
      sent = g_trade.Buy(safe_lots, _Symbol, entry_px, NormalizeDouble(sl_px, digits), NormalizeDouble(tp_px, digits), "APEX:" + sig_id);
   else
      sent = g_trade.Sell(safe_lots, _Symbol, entry_px, NormalizeDouble(sl_px, digits), NormalizeDouble(tp_px, digits), "APEX:" + sig_id);

   if(sent)
     {
      ulong deal_ticket = g_trade.ResultOrder();
      Print("APEX EXECUTED [", sig_id, "] ", direction, " ", safe_lots, " lots @ ", entry_px);
      WriteExecutionAck(sig_id, "EXECUTED", "Order filled via MT5 CTrade", deal_ticket, safe_lots);
     }
   else
     {
      string err = StringFormat("Retcode=%d (%s)", g_trade.ResultRetcode(), g_trade.ResultRetcodeDescription());
      Print("APEX ORDER FAILED [", sig_id, "]: ", err);
      WriteExecutionAck(sig_id, "EXECUTION_ERROR", err, 0, 0.0);
     }
  }

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
  {
   g_canonical_symbol = DetectCanonicalSymbol(_Symbol);
   g_atr_handle = iATR(_Symbol, PERIOD_CURRENT, InpAtrPeriod);

   ApexRiskConfig rcfg;
   rcfg.risk_per_trade_pct    = InpRiskPerTradePct;
   rcfg.max_daily_loss_pct    = InpMaxDailyLossPct;
   rcfg.max_drawdown_pct      = InpMaxDrawdownPct;
   rcfg.max_spread_points     = InpMaxSpreadPoints;
   rcfg.min_margin_level_pct  = InpMinMarginLevelPct;
   rcfg.max_positions_total   = InpMaxPositionsTotal;
   rcfg.max_positions_symbol  = InpMaxPositionsSymbol;
   rcfg.require_demo_account  = InpRequireDemoAccount;
   rcfg.emergency_kill_switch = InpEmergencyKillSwitch;
   rcfg.magic_number          = InpMagicNumber;
   g_risk.Init(rcfg);

   EventSetTimer(MathMax(1, InpPollIntervalSec));
   Print("APEX_AI_SuperAgent v2.11 initialized | Symbol=", _Symbol, " | Canonical=", g_canonical_symbol,
         " | Transport=", EnumToString(InpTransportMode), " | Mode=", EnumToString(InpOperatingMode));
   ProcessBridgeSignal();
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   if(g_atr_handle != INVALID_HANDLE)
      IndicatorRelease(g_atr_handle);
   ApexClearVisuals();
  }

void OnTick()
  {
   ManageOpenPositions();
  }

void OnTimer()
  {
   ProcessBridgeSignal();
   ManageOpenPositions();
  }
//+------------------------------------------------------------------+
