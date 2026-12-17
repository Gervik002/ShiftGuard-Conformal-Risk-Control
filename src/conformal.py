"""Conformal risk control (CRC) variants for budgeted CXR triage under covariate shift.

Triage rule with threshold t: finding k is flagged if p_k(x) >= t; a study is auto-cleared
(no radiologist alert) when no finding is flagged, i.e. max_k p_k(x) < t.
Losses (both monotone non-decreasing in t, bounded in [0,1]):
  study-miss : 1[study auto-cleared]                         evaluated on abnormal studies
  finding-FNR: |{k in Y : p_k < t}| / |Y|                     evaluated on abnormal studies
Larger t => more auto-clears => less radiologist workload, more risk.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

GRID = np.concatenate([np.linspace(0, 0.02, 201), np.linspace(0.0201, 1.0, 1800)])


def loss_matrix(p: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    """Return L[i, g] for abnormal rows only (caller filters). p, y: (n, K)."""
    if kind == "study":
        m = p.max(1)
        return (m[:, None] < GRID[None, :]).astype(np.float32)
    if kind == "finding":
        pos = y.astype(bool)
        npos = pos.sum(1)
        out = np.zeros((len(p), len(GRID)), dtype=np.float32)
        for k in range(p.shape[1]):
            r = pos[:, k]
            if r.any():
                out[r] += (p[r, k][:, None] < GRID[None, :])
        return out / npos[:, None]
    raise ValueError(kind)


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


def crc_threshold(L: np.ndarray, alpha: float, w_cal: np.ndarray | None = None,
                  w_test: np.ndarray | None = None, ucb_delta: float | None = None) -> np.ndarray:
    """Largest grid threshold satisfying the (weighted) CRC condition.

    Unweighted: (sum_i L_i(t) + B) / (n + 1) <= alpha.
    Weighted (test-point specific): (sum_i w_i L_i(t) + w_t B) / (W + w_t) <= alpha.
    With ucb_delta: adds an ESS-based empirical-Bernstein margin to the weighted risk.
    Returns thresholds per test point (array of len(w_test)) or a scalar array of len 1.
    """
    n = L.shape[0]
    if w_cal is None:
        w_cal = np.ones(n)
    if w_test is None:
        w_test = np.ones(1)
    num = w_cal @ L  # (G,) non-decreasing
    W = w_cal.sum()
    if ucb_delta is not None:
        pw = w_cal / W
        r = num / W
        var = np.clip(pw @ (L - r[None]) ** 2, 0, None)
        ne = ess(w_cal)
        lg = np.log(1 / ucb_delta)
        margin = np.sqrt(2 * var * lg / ne) + 7 * lg / (3 * max(ne - 1, 1))
        # inflate numerator by margin * W (monotone envelope keeps search valid)
        num = np.maximum.accumulate(num + margin * W)
    budget = alpha * (W + w_test) - w_test  # (T,)
    idx = np.searchsorted(num, budget, side="right") - 1  # last g with num<=budget
    idx = np.clip(idx, -1, len(GRID) - 1)
    t = np.where(idx >= 0, GRID[np.maximum(idx, 0)], 0.0)
    return t


class DensityRatio:
    """w(x) = p_target(x)/p_source(x) via a probabilistic domain classifier on PCA features."""

    def __init__(self, n_comp: int = 32, C: float = 0.1, clip_q: float = 0.999):
        self.n_comp, self.C, self.clip_q = n_comp, C, clip_q

    def fit(self, f_src: np.ndarray, f_tgt: np.ndarray) -> "DensityRatio":
        X = np.concatenate([f_src, f_tgt]).astype(np.float32)
        self.sc = StandardScaler().fit(X)
        self.pca = PCA(self.n_comp, random_state=0).fit(self.sc.transform(X))
        Z = self.pca.transform(self.sc.transform(X))
        d = np.r_[np.zeros(len(f_src)), np.ones(len(f_tgt))]
        self.clf = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced").fit(Z, d)
        w_src = self._raw(f_src)
        self.cap = np.quantile(w_src, self.clip_q)
        return self

    def _raw(self, f: np.ndarray) -> np.ndarray:
        pr = self.clf.predict_proba(self.pca.transform(self.sc.transform(f.astype(np.float32))))[:, 1]
        pr = np.clip(pr, 1e-6, 1 - 1e-6)
        return pr / (1 - pr)  # balanced classes => prior ratio = 1

    def __call__(self, f: np.ndarray) -> np.ndarray:
        return np.minimum(self._raw(f), self.cap)

    def domain_auc(self, f_src, f_tgt) -> float:
        from sklearn.metrics import roc_auc_score
        s = np.r_[self._raw(f_src), self._raw(f_tgt)]
        return float(roc_auc_score(np.r_[np.zeros(len(f_src)), np.ones(len(f_tgt))], s))


def realized(p: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
    """Realized metrics on an evaluation set given per-point thresholds t (len n or scalar)."""
    t = np.broadcast_to(np.asarray(t, dtype=np.float64), (len(p),))
    m = p.max(1)
    cleared = m < t
    abn = y.sum(1) > 0
    pos = y.astype(bool)
    fn = ((p < t[:, None]) & pos).sum(1)
    fnr = fn[abn] / pos[abn].sum(1)
    return {
        "study_miss": float(cleared[abn].mean()),
        "finding_fnr": float(fnr.mean()),
        "auto_clear": float(cleared.mean()),
        "normal_clear": float(cleared[~abn].mean()) if (~abn).any() else np.nan,
        "t_mean": float(t.mean()),
    }
