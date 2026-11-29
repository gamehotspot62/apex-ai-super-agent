"""Fast holdout backtest & stress-test evaluator using already-trained champion models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib

from apex.backtesting.engine import run_realistic_backtest, run_stress_and_sensitivity_suite
from apex.core.config import ApexConfig
from apex.data.acquisition import HistoricalDataPipeline
from apex.features.pipeline import build_feature_matrix
from apex.labeling.targets import create_triple_barrier_labels
from apex.models.trainer import AssetModelBundle
from run_full_pipeline import generate_phase11_markdown


def main() -> None:
    cfg = ApexConfig(ROOT)
    pipe = HistoricalDataPipeline(cfg)
    models_dir = cfg.path("models_dir")
    reports_path = cfg.path("reports_dir") / "apex_empirical_results.json"
    all_results = json.loads(reports_path.read_text(encoding="utf-8"))

    for sym in cfg.enabled_assets:
        asset_cfg = cfg.get_asset(sym)
        tf = asset_cfg["modeling"]["primary_timeframe"]
        tb_cfg = asset_cfg["modeling"]["triple_barrier"]
        embargo = int(asset_cfg["modeling"]["embargo_bars"])
        min_prob = float(asset_cfg["modeling"]["min_calibrated_probability"])

        df = pipe.load_dataset(sym, tf)
        if len(df) > 20000:
            df = df.iloc[-20000:]
        cross = pipe.load_cross_assets(sym)
        htf = pipe.load_dataset(sym, "H4")

        features = build_feature_matrix(df, sym, cross_assets=cross, higher_tf_df=htf, include_slow_fractal=True)
        labels = create_triple_barrier_labels(
            df,
            atr_period=int(tb_cfg["atr_period"]),
            tp_atr_mult=float(tb_cfg["tp_atr_mult"]),
            sl_atr_mult=float(tb_cfg["sl_atr_mult"]),
            vertical_bars=int(tb_cfg["vertical_bars"]),
        )
        bundle = AssetModelBundle.load(models_dir, sym, tf)
        regime_engine = joblib.load(models_dir / sym / f"{sym}_{tf}_regime.joblib")

        joined = features[bundle.feature_names].join(labels[["tb_label"]]).dropna(subset=["tb_label"])
        cal_end = int(len(joined) * 0.80)
        test_idx = joined.index[cal_end + embargo :]

        X_test = features.loc[test_idx]
        df_test = df.loc[test_idx]
        probs, _, _ = bundle.predict_proba_calibrated(X_test)
        regimes_test = regime_engine.classify_series(X_test)

        specs = asset_cfg["asset"]["contract_specs_default"]
        risk_ov = asset_cfg["risk_overrides"]
        bt = run_realistic_backtest(
            df=df_test,
            probs=probs,
            regimes=regimes_test,
            contract_specs=specs,
            prob_threshold=min_prob,
            sl_atr_mult=float(risk_ov["sl_atr_multiplier"]),
            tp_atr_mult=float(risk_ov["tp_atr_multiplier"]),
            max_hold_bars=int(tb_cfg["vertical_bars"]),
            risk_per_trade_pct=float(risk_ov["risk_per_trade_pct"]),
        )
        stress = run_stress_and_sensitivity_suite(
            df=df_test,
            probs=probs,
            regimes=regimes_test,
            contract_specs=specs,
            base_threshold=min_prob,
        )
        all_results[sym]["backtest"] = bt
        all_results[sym]["stress"] = stress
        print(
            f"[{sym}] p>={min_prob:.2f} | Trades={bt['total_trades']} | WinRate={bt['win_rate']:.2%} | "
            f"NetRet={bt['net_return_pct']:+.2f}% | PF={bt['profit_factor']:.3f} | "
            f"MaxDD={bt['max_drawdown_pct']:.2f}% | MC95DD={bt['monte_carlo_dd95_pct']:.2f}% | DSR={bt['deflated_sharpe_prob']:.4f}"
        )

    reports_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    generate_phase11_markdown(all_results, ROOT / "docs" / "PHASE11_VALIDATION_PERFORMANCE_REPORT.md")


if __name__ == "__main__":
    main()
