//+------------------------------------------------------------------+
//|                                            APEX_ChartVisuals.mqh |
//|     Clean Non-Cluttered Chart Overlays & Intelligence HUD        |
//+------------------------------------------------------------------+
#ifndef APEX_CHART_VISUALS_MQH
#define APEX_CHART_VISUALS_MQH

#define APEX_OBJ_PREFIX "APEX_VIS_"

void ApexDrawHLine(const string name, const double price, const color clr, const ENUM_LINE_STYLE style, const string tooltip)
  {
   if(price <= 0.0)
      return;
   string full = APEX_OBJ_PREFIX + name;
   if(ObjectFind(0, full) < 0)
      ObjectCreate(0, full, OBJ_HLINE, 0, 0, price);
   ObjectSetDouble(0, full, OBJPROP_PRICE, price);
   ObjectSetInteger(0, full, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, full, OBJPROP_STYLE, style);
   ObjectSetInteger(0, full, OBJPROP_WIDTH, 1);
   ObjectSetString(0, full, OBJPROP_TOOLTIP, tooltip);
   ObjectSetInteger(0, full, OBJPROP_SELECTABLE, false);
  }

void ApexRenderHudAndLevels(
   const string canonical,
   const string mode,
   const string stage,
   const string direction,
   const string regime,
   const string h4_bias,
   const string h1_bias,
   const string struct_evt,
   const double p_bull,
   const double p_bear,
   const double p_range,
   const double rr,
   const string top_feature,
   const double bsl,
   const double ssl,
   const double pdh,
   const double pdl,
   const double inv_lvl,
   const double target1,
   const string decision_note
)
  {
   ApexDrawHLine("BSL", bsl, clrOrange, STYLE_DOT, "APEX Buy-Side Liquidity (Swing High)");
   ApexDrawHLine("SSL", ssl, clrDodgerBlue, STYLE_DOT, "APEX Sell-Side Liquidity (Swing Low)");
   ApexDrawHLine("PDH", pdh, clrGoldenrod, STYLE_DASHDOT, "APEX Previous Day High");
   ApexDrawHLine("PDL", pdl, clrCornflowerBlue, STYLE_DASHDOT, "APEX Previous Day Low");
   ApexDrawHLine("INV", inv_lvl, clrCrimson, STYLE_SOLID, "APEX Signal Invalidation / SL");
   ApexDrawHLine("TP1", target1, clrMediumSeaGreen, STYLE_DASH, "APEX Primary Forecast Target");

   string hud = StringFormat(
      "=== APEX AI SUPER AGENT (%s | %s) ===\n"
      "Mode: %s  |  Stage: %s\n"
      "Regime: %s\n"
      "Bias H4/H1: %s / %s  |  Event: %s\n"
      "Calibrated Probs: Bull=%.1f%%  Range=%.1f%%  Bear=%.1f%%\n"
      "Direction: %s  |  Est R:R=%.2f  |  Top Feature: %s\n"
      "Decision: %s",
      canonical, _Symbol,
      mode, stage,
      regime,
      h4_bias, h1_bias, struct_evt,
      p_bull * 100.0, p_range * 100.0, p_bear * 100.0,
      direction, rr, top_feature,
      decision_note
   );
   Comment(hud);
  }

void ApexClearVisuals()
  {
   ObjectsDeleteAll(0, APEX_OBJ_PREFIX);
   Comment("");
  }

#endif // APEX_CHART_VISUALS_MQH
