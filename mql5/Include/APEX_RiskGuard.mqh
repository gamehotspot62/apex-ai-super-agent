//+------------------------------------------------------------------+
//|                                               APEX_RiskGuard.mqh |
//|           Independent MQL5-Side Risk Controls & Position Sizing  |
//+------------------------------------------------------------------+
#ifndef APEX_RISK_GUARD_MQH
#define APEX_RISK_GUARD_MQH

struct ApexRiskConfig
  {
   double   risk_per_trade_pct;
   double   max_daily_loss_pct;
   double   max_drawdown_pct;
   double   max_spread_points;
   double   min_margin_level_pct;
   int      max_positions_total;
   int      max_positions_symbol;
   bool     require_demo_account;
   bool     emergency_kill_switch;
   long     magic_number;
  };

class CApexRiskGuard
  {
private:
   ApexRiskConfig m_cfg;
   double         m_peak_equity;
   double         m_day_start_equity;
   int            m_last_day_of_year;

public:
   void Init(const ApexRiskConfig &cfg)
     {
      m_cfg = cfg;
      double eq = AccountInfoDouble(ACCOUNT_EQUITY);
      m_peak_equity = eq;
      m_day_start_equity = eq;
      MqlDateTime dt;
      TimeToStruct(TimeGMT(), dt);
      m_last_day_of_year = dt.day_of_year;
     }

   void UpdateEquityTrackers()
     {
      double eq = AccountInfoDouble(ACCOUNT_EQUITY);
      if(eq > m_peak_equity)
         m_peak_equity = eq;
      MqlDateTime dt;
      TimeToStruct(TimeGMT(), dt);
      if(dt.day_of_year != m_last_day_of_year)
        {
         m_day_start_equity = eq;
         m_last_day_of_year = dt.day_of_year;
        }
     }

   int CountOpenPositions(const string sym_filter = "")
     {
      int count = 0;
      int total = PositionsTotal();
      for(int i = 0; i < total; i++)
        {
         ulong ticket = PositionGetTicket(i);
         if(ticket == 0)
            continue;
         if(sym_filter != "" && PositionGetString(POSITION_SYMBOL) != sym_filter)
            continue;
         count++;
        }
      return count;
     }

   bool CheckPreTrade(const string symbol, string &reject_reason)
     {
      UpdateEquityTrackers();

      if(m_cfg.emergency_kill_switch)
        {
         reject_reason = "EA_EMERGENCY_KILL_SWITCH_ACTIVE";
         return false;
        }
      if(!TerminalInfoInteger(TERMINAL_CONNECTED))
        {
         reject_reason = "TERMINAL_DISCONNECTED";
         return false;
        }
      if(m_cfg.require_demo_account && AccountInfoInteger(ACCOUNT_TRADE_MODE) != ACCOUNT_TRADE_MODE_DEMO)
        {
         reject_reason = "DEMO_ACCOUNT_REQUIRED_BY_SAFETY_CONFIG";
         return false;
        }
      double spread_pts = (double)SymbolInfoInteger(symbol, SYMBOL_SPREAD);
      if(spread_pts > m_cfg.max_spread_points)
        {
         reject_reason = StringFormat("SPREAD_EXCEEDS_LIMIT (%.1f > %.1f)", spread_pts, m_cfg.max_spread_points);
         return false;
        }
      double eq = AccountInfoDouble(ACCOUNT_EQUITY);
      double dd_pct = (m_peak_equity > 0.0) ? ((m_peak_equity - eq) / m_peak_equity * 100.0) : 0.0;
      if(dd_pct >= m_cfg.max_drawdown_pct)
        {
         reject_reason = StringFormat("MAX_DRAWDOWN_BREACHED (%.2f%%)", dd_pct);
         return false;
        }
      double daily_loss_pct = (m_day_start_equity > 0.0) ? ((m_day_start_equity - eq) / m_day_start_equity * 100.0) : 0.0;
      if(daily_loss_pct >= m_cfg.max_daily_loss_pct)
        {
         reject_reason = StringFormat("MAX_DAILY_LOSS_BREACHED (%.2f%%)", daily_loss_pct);
         return false;
        }
      double mlevel = AccountInfoDouble(ACCOUNT_MARGIN_LEVEL);
      if(mlevel > 0.0 && mlevel < m_cfg.min_margin_level_pct)
        {
         reject_reason = StringFormat("MARGIN_LEVEL_LOW (%.1f%%)", mlevel);
         return false;
        }
      if(CountOpenPositions("") >= m_cfg.max_positions_total)
        {
         reject_reason = "MAX_SIMULTANEOUS_POSITIONS_REACHED";
         return false;
        }
      if(CountOpenPositions(symbol) >= m_cfg.max_positions_symbol)
        {
         reject_reason = "MAX_SYMBOL_POSITIONS_REACHED";
         return false;
        }
      reject_reason = "OK";
      return true;
     }

   double ComputeSafeLots(const string symbol, const double entry_px, const double sl_px, const double suggested_lots)
     {
      double eq = AccountInfoDouble(ACCOUNT_EQUITY);
      double risk_money = eq * (m_cfg.risk_per_trade_pct / 100.0);
      double sl_dist = MathAbs(entry_px - sl_px);
      double tick_size = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_SIZE);
      double tick_val  = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_VALUE);
      double vol_min   = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MIN);
      double vol_max   = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MAX);
      double vol_step  = SymbolInfoDouble(symbol, SYMBOL_VOLUME_STEP);

      if(sl_dist <= 0.0 || tick_size <= 0.0 || tick_val <= 0.0 || vol_step <= 0.0)
         return 0.0;

      double loss_per_lot = (sl_dist / tick_size) * tick_val;
      if(loss_per_lot <= 0.0)
         return 0.0;

      double local_lots = MathFloor((risk_money / loss_per_lot) / vol_step) * vol_step;
      double final_lots = (suggested_lots > 0.0) ? MathMin(local_lots, suggested_lots) : local_lots;
      final_lots = MathMax(0.0, MathMin(final_lots, vol_max));
      if(final_lots < vol_min)
         return 0.0;
      return NormalizeDouble(final_lots, 2);
     }
  };

#endif // APEX_RISK_GUARD_MQH
