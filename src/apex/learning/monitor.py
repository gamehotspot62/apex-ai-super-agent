"""Phase XIV: Continuous Learning, Drift Detection, and Controlled Champion-Challenger Pipeline.

Governance safeguards:
- Detects feature distribution drift via Population Stability Index (PSI) and Kolmogorov-Smirnov test.
- Detects concept drift / calibration degradation via rolling Brier score deterioration.
- Supports training a Challenger candidate and comparing out-of-sample against the Champion.
- NEVER automatically promotes a challenger to live execution and NEVER alters risk limits.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from apex.models.trainer import AssetModelBundle


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI). >0.10 moderate drift, >0.20 significant drift."""
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    if len(ref) < 30 or len(cur) < 30:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / len(ref), 1e-6, 1.0)
    cur_pct = np.clip(cur_counts / len(cur), 1e-6, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


class DriftAndGovernanceMonitor:
    """Monitors feature drift, concept drift, and enforces champion-challenger promotion gates."""

    def __init__(self, psi_threshold: float = 0.20, brier_degradation_pct: float = 15.0) -> None:
        self.psi_threshold = psi_threshold
        self.brier_degradation_pct = brier_degradation_pct

    def check_feature_drift(
        self,
        reference_features: pd.DataFrame,
        live_features: pd.DataFrame,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        drifted: List[Dict[str, Any]] = []
        psi_scores: Dict[str, float] = {}
        for feat in feature_names:
            if feat not in reference_features.columns or feat not in live_features.columns:
                continue
            ref_v = reference_features[feat].to_numpy(dtype=np.float64)
            cur_v = live_features[feat].to_numpy(dtype=np.float64)
            psi = compute_psi(ref_v, cur_v)
            psi_scores[feat] = round(psi, 4)
            ks_stat, ks_p = (
                stats.ks_2samp(ref_v[np.isfinite(ref_v)], cur_v[np.isfinite(cur_v)])
                if np.isfinite(ref_v).sum() > 20 and np.isfinite(cur_v).sum() > 20
                else (0.0, 1.0)
            )
            if psi >= self.psi_threshold:
                drifted.append({"feature": feat, "psi": round(psi, 4), "ks_p": round(float(ks_p), 5)})

        max_psi = max(psi_scores.values()) if psi_scores else 0.0
        return {
            "checked_utc": datetime.now(timezone.utc).isoformat(),
            "drift_alert": len(drifted) > 0,
            "max_psi": round(max_psi, 4),
            "drifted_features_count": len(drifted),
            "drifted_features": drifted,
            "all_psi": psi_scores,
        }

    def check_concept_drift(self, baseline_brier: float, recent_brier: float) -> Dict[str, Any]:
        degradation_pct = ((recent_brier - baseline_brier) / max(baseline_brier, 1e-6)) * 100.0
        alert = degradation_pct >= self.brier_degradation_pct
        return {
            "baseline_brier": round(baseline_brier, 5),
            "recent_brier": round(recent_brier, 5),
            "degradation_pct": round(degradation_pct, 2),
            "concept_drift_alert": bool(alert),
            "recommendation": "RETRAIN_CHALLENGER_FOR_OOS_REVIEW" if alert else "MODEL_HEALTHY",
        }

    def evaluate_challenger(
        self,
        champion_metrics: Dict[str, float],
        challenger_metrics: Dict[str, float],
        auto_promote_allowed: bool = False,
    ) -> Dict[str, Any]:
        """
        Compare Challenger against Champion on independent out-of-sample metrics.
        Even when Challenger beats Champion, `auto_promote_allowed` defaults to False so human
        review and forward demo verification are strictly required.
        """
        brier_improved = challenger_metrics["brier_score"] < champion_metrics["brier_score"] * 0.99
        auc_non_degraded = challenger_metrics["roc_auc_ovr"] >= champion_metrics["roc_auc_ovr"] - 0.005
        ece_improved = challenger_metrics["ece"] <= champion_metrics["ece"] + 0.005
        qualifies = bool(brier_improved and auc_non_degraded and ece_improved)
        return {
            "evaluated_utc": datetime.now(timezone.utc).isoformat(),
            "qualifies_for_forward_demo": qualifies,
            "promoted_to_live": False,  # Governance rule: never auto-promote directly to live
            "auto_promote_policy": auto_promote_allowed,
            "brier_delta": round(challenger_metrics["brier_score"] - champion_metrics["brier_score"], 5),
            "roc_auc_delta": round(challenger_metrics["roc_auc_ovr"] - champion_metrics["roc_auc_ovr"], 4),
            "decision": (
                "APPROVE_FOR_DEMO_SHADOW_TESTING" if qualifies else "REJECT_KEEP_CHAMPION"
            ),
        }

    def archive_and_rollback(self, models_dir: Path, symbol: str, timeframe: str, backup_file: Path) -> bool:
        """Safely roll back a production champion model to a verified archived version."""
        target = models_dir / symbol.upper() / f"{symbol.upper()}_{timeframe.upper()}_champion.joblib"
        if not backup_file.exists():
            return False
        if target.exists():
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            shutil.copy2(target, target.with_name(f"{target.stem}_pre_rollback_{ts}.joblib"))
        shutil.copy2(backup_file, target)
        return True
