"""Phase IV: Scientific Discovery of Genuine Leading Predictive Variables.

Tests every candidate feature across multiple statistical methodologies:
- Lead-lag Spearman Information Coefficient (IC) across horizons (1, 3, 6, 12, 24 bars)
- Mutual Information (nonlinear dependency)
- Granger causality / predictability F-test (stationary return predictability)
- Conditional hit rate, false positive rate, false negative rate, precision, recall
- Average & median historical signal lead time (bars to peak excursion after feature extremity)
- Out-of-sample split stability (Train IC vs Validation IC sign & decay)
- Benjamini-Hochberg False Discovery Rate (FDR) multiple-hypothesis correction
- Bootstrap 95% confidence interval for out-of-sample IC
- Correlation clustering / redundancy pruning to yield a compact Leading Market Intelligence Dataset
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.stattools import grangercausalitytests

from apex.labeling.targets import compute_multi_horizon_returns, create_triple_barrier_labels

logger = logging.getLogger("apex.discovery")


def benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """Adjust p-values using the Benjamini-Hochberg FDR procedure."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked_p = p[order]
    adj = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked_p[i] * n / (i + 1))
        adj[i] = val
        prev = val
    result = np.empty(n, dtype=np.float64)
    result[order] = np.clip(adj, 0.0, 1.0)
    return result


def _bootstrap_ic_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 200, seed: int = 42) -> Tuple[float, float]:
    """Block-bootstrap 95% CI for Spearman IC to respect financial autocorrelation."""
    n = len(x)
    if n < 60:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    block = max(5, min(24, n // 20))
    n_blocks = max(1, n // block)
    ics = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])
        r, _ = stats.spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            ics.append(r)
    if not ics:
        return (0.0, 0.0)
    return float(np.percentile(ics, 2.5)), float(np.percentile(ics, 97.5))


def _granger_min_pvalue(feature: pd.Series, target_ret: pd.Series, maxlag: int = 4) -> float:
    """Run stationary Granger predictability test (does lagged feature improve return forecast?)."""
    joined = pd.concat([target_ret, feature], axis=1).dropna()
    if len(joined) < 120 or joined.iloc[:, 1].std() < 1e-10:
        return 1.0
    # Use last 3000 observations for fast stable asymptotic testing
    joined = joined.iloc[-3000:]
    try:
        res = grangercausalitytests(joined.to_numpy(), maxlag=maxlag, verbose=False)
        pvals = [res[lag][0]["ssr_ftest"][1] for lag in range(1, maxlag + 1)]
        return float(np.nanmin(pvals))
    except Exception:
        return 1.0


def discover_leading_variables(
    ohlcv: pd.DataFrame,
    features: pd.DataFrame,
    symbol: str,
    horizons_bars: Tuple[int, ...] = (1, 3, 6, 12, 24),
    primary_horizon: int = 12,
    max_selected: int = 18,
    redundancy_corr_threshold: float = 0.80,
) -> Dict[str, Any]:
    """
    Execute Phase IV leading predictive variable discovery on real historical data.

    Splits chronologically (65% discovery/train, 35% out-of-sample holdout) so that
    out-of-sample stability and performance decay are measured honestly.
    """
    fwd = compute_multi_horizon_returns(ohlcv, horizons_bars=horizons_bars)
    tb = create_triple_barrier_labels(ohlcv, vertical_bars=primary_horizon)

    aligned = features.join(fwd).join(tb[["tb_label", "tb_time_to_event", "vol_expansion_label"]])
    aligned = aligned.dropna(subset=[f"fwd_ret_{primary_horizon}b", "tb_label"])

    n = len(aligned)
    split_idx = int(n * 0.65)
    train_df = aligned.iloc[:split_idx]
    oos_df = aligned.iloc[split_idx:]

    feature_cols = [c for c in features.columns if c in aligned.columns]
    records: List[Dict[str, Any]] = []

    target_dir_col = f"fwd_ret_{primary_horizon}b"
    target_vol_col = f"fwd_abs_ret_{primary_horizon}b"

    # Compute Mutual Information in batch on training slice
    X_tr_mi = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_tr_dir = train_df[target_dir_col].to_numpy()
    y_tr_vol = train_df[target_vol_col].to_numpy()
    mi_dir = mutual_info_regression(X_tr_mi, y_tr_dir, random_state=42, n_neighbors=5)
    mi_vol = mutual_info_regression(X_tr_mi, y_tr_vol, random_state=42, n_neighbors=5)
    mi_dir_map = dict(zip(feature_cols, mi_dir))
    mi_vol_map = dict(zip(feature_cols, mi_vol))

    for col in feature_cols:
        tr_sub = train_df[[col, target_dir_col, target_vol_col, "tb_label", "tb_time_to_event"]].dropna()
        oos_sub = oos_df[[col, target_dir_col, target_vol_col, "tb_label", "tb_time_to_event"]].dropna()
        if len(tr_sub) < 100 or len(oos_sub) < 60 or tr_sub[col].std() < 1e-10 or oos_sub[col].std() < 1e-10:
            continue

        # Directional Spearman IC (Train & OOS)
        ic_tr, p_tr = stats.spearmanr(tr_sub[col], tr_sub[target_dir_col])
        ic_oos, p_oos = stats.spearmanr(oos_sub[col], oos_sub[target_dir_col])

        # Volatility-expansion Spearman IC (Train & OOS)
        vic_tr, vp_tr = stats.spearmanr(tr_sub[col], tr_sub[target_vol_col])
        vic_oos, vp_oos = stats.spearmanr(oos_sub[col], oos_sub[target_vol_col])

        # Multi-horizon IC curve to find optimal lead horizon
        horizon_ics: Dict[int, float] = {}
        for h in horizons_bars:
            hcol = f"fwd_ret_{h}b"
            sub_h = oos_df[[col, hcol]].dropna()
            r_h, _ = stats.spearmanr(sub_h[col], sub_h[hcol]) if len(sub_h) > 50 else (0.0, 1.0)
            horizon_ics[h] = float(r_h) if np.isfinite(r_h) else 0.0
        best_horizon = max(horizon_ics.keys(), key=lambda h: abs(horizon_ics[h]))

        # Conditional classification diagnostics on OOS (top/bottom 20% extreme feature triggers)
        sign_dir = 1.0 if ic_tr >= 0 else -1.0
        q_hi = tr_sub[col].quantile(0.80)
        q_lo = tr_sub[col].quantile(0.20)
        oos_x = oos_sub[col]
        pred_signal = np.where(oos_x >= q_hi, sign_dir, np.where(oos_x <= q_lo, -sign_dir, 0.0))
        actual_dir = np.sign(oos_sub[target_dir_col].to_numpy())
        active_mask = pred_signal != 0
        if active_mask.sum() >= 10:
            dir_acc = float(np.mean(pred_signal[active_mask] == actual_dir[active_mask]))
            tp = float(np.sum((pred_signal == 1) & (actual_dir == 1)))
            fp = float(np.sum((pred_signal == 1) & (actual_dir != 1)))
            fn = float(np.sum((pred_signal != 1) & (actual_dir == 1)))
            tn = float(np.sum((pred_signal != 1) & (actual_dir != 1)))
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            fpr = fp / (fp + tn + 1e-9)
            fnr = fn / (fn + tp + 1e-9)
            lead_times = oos_sub.loc[active_mask, "tb_time_to_event"].dropna()
            avg_lead = float(lead_times.mean()) if len(lead_times) else float(primary_horizon)
            med_lead = float(lead_times.median()) if len(lead_times) else float(primary_horizon)
        else:
            dir_acc, precision, recall, fpr, fnr = 0.5, 0.5, 0.0, 0.0, 1.0
            avg_lead, med_lead = float(primary_horizon), float(primary_horizon)

        # Granger predictability test on 1-bar returns
        granger_p = _granger_min_pvalue(train_df[col], train_df["fwd_ret_1b"], maxlag=4)

        # Out-of-sample stability & bootstrap CI
        same_sign_dir = (ic_tr * ic_oos) > 0
        same_sign_vol = (vic_tr * vic_oos) > 0
        decay_ratio = abs(ic_oos) / (abs(ic_tr) + 1e-9)
        ci_lo, ci_hi = _bootstrap_ic_ci(
            oos_sub[col].to_numpy(), oos_sub[target_dir_col].to_numpy(), n_boot=120
        )

        # Composite scientific score balancing OOS directional IC, OOS vol-expansion IC, MI, and sign stability
        dir_strength = abs(ic_oos) * (1.0 if same_sign_dir else 0.25)
        vol_strength = abs(vic_oos) * (1.0 if same_sign_vol else 0.25)
        composite = 0.55 * dir_strength + 0.30 * vol_strength + 0.15 * float(mi_dir_map.get(col, 0.0) + mi_vol_map.get(col, 0.0))

        records.append(
            {
                "feature": col,
                "ic_train": float(ic_tr) if np.isfinite(ic_tr) else 0.0,
                "ic_oos": float(ic_oos) if np.isfinite(ic_oos) else 0.0,
                "p_val_oos": float(p_oos) if np.isfinite(p_oos) else 1.0,
                "vol_ic_train": float(vic_tr) if np.isfinite(vic_tr) else 0.0,
                "vol_ic_oos": float(vic_oos) if np.isfinite(vic_oos) else 0.0,
                "vol_p_val_oos": float(vp_oos) if np.isfinite(vp_oos) else 1.0,
                "mi_dir": float(mi_dir_map.get(col, 0.0)),
                "mi_vol": float(mi_vol_map.get(col, 0.0)),
                "granger_p_val": granger_p,
                "best_lead_horizon_bars": int(best_horizon),
                "avg_lead_time_bars": round(avg_lead, 2),
                "median_lead_time_bars": round(med_lead, 2),
                "oos_direction_accuracy": round(dir_acc, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "false_positive_rate": round(fpr, 4),
                "false_negative_rate": round(fnr, 4),
                "oos_sign_stable_dir": bool(same_sign_dir),
                "oos_sign_stable_vol": bool(same_sign_vol),
                "ic_decay_ratio": round(float(decay_ratio), 3),
                "oos_ic_ci95_low": round(ci_lo, 4),
                "oos_ic_ci95_high": round(ci_hi, 4),
                "composite_score": round(float(composite), 5),
                "horizon_ics": {str(k): round(v, 4) for k, v in horizon_ics.items()},
            }
        )

    res_df = pd.DataFrame(records)
    if res_df.empty:
        return {"symbol": symbol, "selected_features": [], "all_features": []}

    # Benjamini-Hochberg FDR correction across all tested candidate features
    res_df["fdr_q_dir"] = benjamini_hochberg_fdr(res_df["p_val_oos"].to_numpy())
    res_df["fdr_q_vol"] = benjamini_hochberg_fdr(res_df["vol_p_val_oos"].to_numpy())
    res_df["statistically_significant_dir"] = (res_df["fdr_q_dir"] < 0.05) & res_df["oos_sign_stable_dir"]
    res_df["statistically_significant_vol"] = (res_df["fdr_q_vol"] < 0.05) & res_df["oos_sign_stable_vol"]
    res_df = res_df.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # Redundancy pruning via Spearman correlation matrix on training set
    selected: List[str] = []
    corr_mat = train_df[res_df["feature"].tolist()].corr(method="spearman").abs()
    for feat in res_df["feature"].tolist():
        if len(selected) >= max_selected:
            break
        redundant = False
        for s in selected:
            if s in corr_mat.index and feat in corr_mat.columns and corr_mat.loc[s, feat] >= redundancy_corr_threshold:
                redundant = True
                break
        if not redundant:
            selected.append(feat)

    res_df["selected_for_model"] = res_df["feature"].isin(selected)

    return {
        "symbol": symbol,
        "total_bars_evaluated": int(n),
        "train_bars": int(split_idx),
        "oos_bars": int(n - split_idx),
        "candidate_features_tested": int(len(res_df)),
        "significant_directional_fdr05": int(res_df["statistically_significant_dir"].sum()),
        "significant_volatility_fdr05": int(res_df["statistically_significant_vol"].sum()),
        "selected_features": selected,
        "top_ranked": res_df.head(25).to_dict(orient="records"),
        "all_features": res_df.to_dict(orient="records"),
    }
