"""Phase VII: Intelligent Market Regime Detection Engine.

Combines unsupervised Gaussian Hidden Markov Models (HMM) on volatility/return states
with deterministic structural/microstructure classifiers to categorize live conditions
into all 12 APEX regimes and provide regime-conditioned model weighting.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from apex.core.types import MarketRegime, RegimeAssessment


class MarketRegimeEngine:
    """12-state hybrid HMM + structural regime classification engine."""

    def __init__(self, n_hmm_states: int = 3, random_state: int = 42) -> None:
        self.n_hmm_states = n_hmm_states
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.hmm: Optional[GaussianHMM] = None
        self.state_vol_order: Dict[int, int] = {}  # maps raw HMM state -> 0 (low vol), 1 (mid), 2 (high)
        self.fitted = False

    def _extract_hmm_matrix(self, features: pd.DataFrame) -> np.ndarray:
        cols = [
            c
            for c in ["vol_garman_klass_20", "vol_atr_ratio_14_50", "struct_trend_slope", "pa_efficiency_10"]
            if c in features.columns
        ]
        if not cols:
            return np.zeros((len(features), 2), dtype=np.float64)
        mat = features[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        return np.clip(mat, -10.0, 10.0)

    def fit(self, features: pd.DataFrame) -> "MarketRegimeEngine":
        mat = self._extract_hmm_matrix(features)
        if len(mat) < 150:
            self.fitted = False
            return self
        Xs = self.scaler.fit_transform(mat)
        hmm = GaussianHMM(
            n_components=self.n_hmm_states,
            covariance_type="diag",
            n_iter=100,
            random_state=self.random_state,
        )
        try:
            hmm.fit(Xs)
            # Rank HMM states by mean volatility (column 0) so state labels are deterministic
            vol_means = hmm.means_[:, 0]
            order = np.argsort(vol_means)
            self.state_vol_order = {int(raw_s): int(rank) for rank, raw_s in enumerate(order)}
            self.hmm = hmm
            self.fitted = True
        except Exception:
            self.fitted = False
        return self

    def classify_series(self, features: pd.DataFrame) -> pd.Series:
        """Vectorized causal regime classification for historical backtesting & regime-stratified IC."""
        n = len(features)
        if n == 0:
            return pd.Series(dtype=object)

        hmm_ranks = np.ones(n, dtype=int)
        if self.fitted and self.hmm is not None:
            mat = self._extract_hmm_matrix(features)
            Xs = self.scaler.transform(mat)
            try:
                raw_states = self.hmm.predict(Xs)
                hmm_ranks = np.array([self.state_vol_order.get(int(s), 1) for s in raw_states], dtype=int)
            except Exception:
                pass

        regimes: List[str] = []
        ema_align = features.get("struct_ema_align", pd.Series(0.0, index=features.index)).fillna(0.0).to_numpy()
        eff = features.get("pa_efficiency_10", pd.Series(0.3, index=features.index)).fillna(0.3).to_numpy()
        vol_pct = features.get("vol_hist_percentile_100", pd.Series(0.5, index=features.index)).fillna(0.5).to_numpy() * 100.0
        squeeze = features.get("vol_squeeze_on", pd.Series(0.0, index=features.index)).fillna(0.0).to_numpy()
        atr_ratio = features.get("vol_atr_ratio_14_50", pd.Series(1.0, index=features.index)).fillna(1.0).to_numpy()
        choch = features.get("struct_choch", pd.Series(0.0, index=features.index)).fillna(0.0).to_numpy()
        cmf = features.get("mom_cmf_20", pd.Series(0.0, index=features.index)).fillna(0.0).to_numpy()
        eia_win = features.get("time_eia_window", pd.Series(0.0, index=features.index)).fillna(0.0).to_numpy()
        entropy = features.get("vol_shannon_entropy_48", pd.Series(0.7, index=features.index)).fillna(0.7).to_numpy()

        for i in range(n):
            reg = self._classify_point(
                ema_align=float(ema_align[i]),
                efficiency=float(eff[i]),
                vol_pct=float(vol_pct[i]),
                squeeze=float(squeeze[i]),
                atr_ratio=float(atr_ratio[i]),
                choch=float(choch[i]),
                cmf=float(cmf[i]),
                news_flag=bool(eia_win[i] > 0.5 and atr_ratio[i] > 1.4),
                entropy=float(entropy[i]),
                hmm_vol_rank=int(hmm_ranks[i]),
            )
            regimes.append(reg.value)
        return pd.Series(regimes, index=features.index, name="market_regime")

    def _classify_point(
        self,
        ema_align: float,
        efficiency: float,
        vol_pct: float,
        squeeze: float,
        atr_ratio: float,
        choch: float,
        cmf: float,
        news_flag: bool,
        entropy: float,
        hmm_vol_rank: int,
    ) -> MarketRegime:
        if news_flag or atr_ratio > 2.2:
            return MarketRegime.NEWS_DRIVEN_VOLATILITY
        if entropy > 0.96 and efficiency < 0.12 and hmm_vol_rank == 2:
            return MarketRegime.ABNORMAL_UNCERTAIN
        if abs(choch) > 0.5:
            return MarketRegime.TREND_TRANSITION
        if squeeze > 0.5 and vol_pct < 30.0:
            return MarketRegime.LOW_VOL_COMPRESSION
        if (vol_pct > 85.0 or atr_ratio > 1.5) and hmm_vol_rank == 2:
            return MarketRegime.HIGH_VOL_EXPANSION
        if ema_align >= 0.85 and efficiency >= 0.35:
            return MarketRegime.STRONG_BULLISH_TREND
        if ema_align <= -0.85 and efficiency >= 0.35:
            return MarketRegime.STRONG_BEARISH_TREND
        if ema_align >= 0.33:
            return MarketRegime.WEAK_BULLISH_TREND
        if ema_align <= -0.33:
            return MarketRegime.WEAK_BEARISH_TREND
        if abs(ema_align) < 0.33 and cmf > 0.12:
            return MarketRegime.ACCUMULATION_LIKE
        if abs(ema_align) < 0.33 and cmf < -0.12:
            return MarketRegime.DISTRIBUTION_LIKE
        return MarketRegime.RANGE_CONSOLIDATION

    def assess_latest(self, features: pd.DataFrame, symbol: str) -> RegimeAssessment:
        """Assess the latest bar's market regime, HMM posterior probabilities, and model weights."""
        if features.empty:
            return RegimeAssessment(
                symbol=symbol,
                timestamp_utc="",
                regime=MarketRegime.ABNORMAL_UNCERTAIN,
                tradable=False,
            )

        last = features.iloc[-1]
        ts = str(features.index[-1])
        hmm_rank = 1
        probs: List[float] = []
        trans_prob = 0.0

        if self.fitted and self.hmm is not None:
            mat = self._extract_hmm_matrix(features.tail(200))
            Xs = self.scaler.transform(mat)
            try:
                post = self.hmm.predict_proba(Xs)[-1]
                raw_s = int(np.argmax(post))
                hmm_rank = self.state_vol_order.get(raw_s, 1)
                probs = [round(float(p), 4) for p in post]
                trans_prob = round(float(1.0 - self.hmm.transmat_[raw_s, raw_s]), 4)
            except Exception:
                pass

        vol_pct = float(last.get("vol_hist_percentile_100", 0.5)) * 100.0
        ema_align = float(last.get("struct_ema_align", 0.0))
        eff = float(last.get("pa_efficiency_10", 0.3))
        regime = self._classify_point(
            ema_align=ema_align,
            efficiency=eff,
            vol_pct=vol_pct,
            squeeze=float(last.get("vol_squeeze_on", 0.0)),
            atr_ratio=float(last.get("vol_atr_ratio_14_50", 1.0)),
            choch=float(last.get("struct_choch", 0.0)),
            cmf=float(last.get("mom_cmf_20", 0.0)),
            news_flag=bool(float(last.get("time_eia_window", 0.0)) > 0.5 and float(last.get("vol_atr_ratio_14_50", 1.0)) > 1.4),
            entropy=float(last.get("vol_shannon_entropy_48", 0.7)),
            hmm_vol_rank=hmm_rank,
        )

        # Regime-conditioned ensemble weights favoring robust models per market state
        if regime in (MarketRegime.STRONG_BULLISH_TREND, MarketRegime.STRONG_BEARISH_TREND):
            weights = {"lightgbm": 0.40, "xgboost": 0.35, "logistic": 0.15, "extra_trees": 0.10}
        elif regime in (MarketRegime.LOW_VOL_COMPRESSION, MarketRegime.ACCUMULATION_LIKE, MarketRegime.DISTRIBUTION_LIKE):
            weights = {"lightgbm": 0.35, "xgboost": 0.30, "random_forest": 0.20, "logistic": 0.15}
        elif regime in (MarketRegime.HIGH_VOL_EXPANSION, MarketRegime.TREND_TRANSITION):
            weights = {"logistic": 0.35, "random_forest": 0.30, "lightgbm": 0.20, "xgboost": 0.15}
        else:
            weights = {"lightgbm": 0.30, "xgboost": 0.30, "random_forest": 0.20, "logistic": 0.20}

        tradable = regime not in (MarketRegime.NEWS_DRIVEN_VOLATILITY, MarketRegime.ABNORMAL_UNCERTAIN)
        return RegimeAssessment(
            symbol=symbol,
            timestamp_utc=ts,
            regime=regime,
            hmm_state=hmm_rank,
            hmm_state_probs=probs,
            volatility_percentile=round(vol_pct, 2),
            trend_strength=round(abs(ema_align) * eff, 4),
            transition_probability=trans_prob,
            tradable=tradable,
            recommended_model_weights=weights,
        )
