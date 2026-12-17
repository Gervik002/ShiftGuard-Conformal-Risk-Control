"""Repeated-split evaluation of CRC variants under deployment-site covariate shift.

Usage: python src/evaluate.py --backbone convnext_tiny --repeats 100
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from conformal import DensityRatio, crc_threshold, ess, loss_matrix, realized

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
TARGETS = ["source", "T3_mild", "T1_rural_tele", "T2_portable_icu", "T4_extreme_photo", "T5_subtle_casemix",
           "T6_subtle_rural"]
CASEMIX = {"T5_subtle_casemix": "source", "T6_subtle_rural": "T1_rural_tele"}
TILT_BETA = 1.0
N_SEL = 8000
SETTINGS = [("study", 0.05), ("study", 0.10), ("finding", 0.10), ("finding", 0.20)]
ESS_GUARD = 100
DELTA = 0.1
N_FEW = 200


def mean_auroc(y, p):
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]))


def ece_max(y, p, bins=15):
    """ECE of the study-level abnormal score max_k p_k vs. any-finding label."""
    s, a = p.max(1), (y.sum(1) > 0).astype(float)
    e = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(e[:-1], e[1:]):
        m = (s >= lo) & (s < hi)
        if m.any():
            tot += m.mean() * abs(a[m].mean() - s[m].mean())
    return float(tot)


def casemix_select(rng, p_base: np.ndarray, beta: float = TILT_BETA, n_sel: int = N_SEL) -> np.ndarray:
    """Covariate (case-mix) shift by exponential tilting on image appearance only:
    P(select | x) ∝ exp(-beta * z(x)), z = standardised logit of the study-level abnormality score.
    Selection depends on X only, so P(Y|X) is unchanged (valid covariate shift). Favours visually
    subtle studies, e.g. an outpatient/screening population with early disease."""
    m = np.clip(p_base.max(1), 1e-6, 1 - 1e-6)
    z = np.log(m / (1 - m))
    z = (z - z.mean()) / z.std()
    pr = np.exp(-beta * z)
    return rng.choice(len(pr), n_sel, replace=False, p=pr / pr.sum())


def run_repeat(rng, d, tgt):
    p_s, f_s, y_s = d["p_val"], d["f_val"], d["y_val"]
    if tgt in CASEMIX:
        base = CASEMIX[tgt]
        sel = casemix_select(rng, d[f"p_{base}"])
        p_t, f_t, y_t = d[f"p_{base}"][sel], d[f"f_{base}"][sel], d["y_test"][sel]
    else:
        p_t, f_t, y_t = d[f"p_{tgt}"], d[f"f_{tgt}"], d["y_test"]
    ns, nt = len(p_s), len(p_t)
    ps = rng.permutation(ns)
    fit_i, cal_i = ps[: int(0.3 * ns)], ps[int(0.3 * ns):]
    pt = rng.permutation(nt)
    pool_i, ev_i = pt[: nt // 2], pt[nt // 2:]
    dr = DensityRatio().fit(f_s[fit_i], f_t[pool_i])
    w_cal_all = dr(f_s[cal_i])
    w_ev = dr(f_t[ev_i])
    dom_auc = dr.domain_auc(f_s[fit_i], f_t[pool_i])
    abn_cal = y_s[cal_i].sum(1) > 0
    few_i = rng.choice(pool_i, N_FEW, replace=False)
    rows = []
    for kind, alpha in SETTINGS:
        Lc = loss_matrix(p_s[cal_i][abn_cal], y_s[cal_i][abn_cal], kind)
        wc = w_cal_all[abn_cal]
        n_eff = ess(wc)
        th = {}
        th["CRC (source)"] = crc_threshold(Lc, alpha)
        th["CRC+UCB (source)"] = crc_threshold(Lc, alpha, ucb_delta=DELTA)
        th["Weighted CRC"] = crc_threshold(Lc, alpha, wc, w_ev)
        sg = crc_threshold(Lc, alpha, wc, w_ev, ucb_delta=DELTA)
        th["ShiftGuard (ours)"] = sg if n_eff >= ESS_GUARD else np.zeros_like(sg)
        for name, idx in (("Few-label CRC (n=200)", few_i), ("Oracle target CRC", pool_i)):
            ab = y_t[idx].sum(1) > 0
            th[name] = crc_threshold(loss_matrix(p_t[idx][ab], y_t[idx][ab], kind), alpha)
        for m, t in th.items():
            r = realized(p_t[ev_i], y_t[ev_i], t)
            r.update(target=tgt, method=m, loss=kind, alpha=alpha, ess=n_eff, ess_frac=n_eff / len(wc),
                     domain_auc=dom_auc, guard=int(n_eff < ESS_GUARD) if m.startswith("Shift") else 0)
            r["risk"] = r["study_miss"] if kind == "study" else r["finding_fnr"]
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--repeats", type=int, default=100)
    args = ap.parse_args()
    out = ROOT / "results" / args.backbone
    d = dict(np.load(out / "outputs.npz"))
    for k in list(d):
        if k.startswith("f_"):
            d[k] = d[k].astype(np.float32)
    perf = {"clean": {"auroc": mean_auroc(d["y_test"], d["p_clean"]), "ece": ece_max(d["y_test"], d["p_clean"])},
            "source_cal(val)": {"auroc": mean_auroc(d["y_val"], d["p_val"]), "ece": ece_max(d["y_val"], d["p_val"])}}
    for t in TARGETS:
        if t in CASEMIX:
            sel = casemix_select(np.random.default_rng(0), d[f"p_{CASEMIX[t]}"])
            yy, pp = d["y_test"][sel], d[f"p_{CASEMIX[t]}"][sel]
            perf[t] = {"auroc": mean_auroc(yy, pp), "ece": ece_max(yy, pp),
                       "abnormal_prev": float((yy.sum(1) > 0).mean())}
            continue
        perf[t] ={"auroc": mean_auroc(d["y_test"], d[f"p_{t}"]), "ece": ece_max(d["y_test"], d[f"p_{t}"])}
    (out / "performance.json").write_text(json.dumps(perf, indent=1))
    logger.info("performance %s", json.dumps(perf))
    rows = []
    t0 = time.time()
    for tgt in TARGETS:
        rng = np.random.default_rng(12345)
        for r in range(args.repeats):
            for row in run_repeat(rng, d, tgt):
                row["rep"] = r
                rows.append(row)
        logger.info("%s done (%.0fs)", tgt, time.time() - t0)
    df = pd.DataFrame(rows)
    df.to_csv(out / "eval_raw.csv", index=False)
    g = df.groupby(["target", "loss", "alpha", "method"])
    summ = g.agg(risk_mean=("risk", "mean"), risk_sd=("risk", "std"),
                 auto_clear=("auto_clear", "mean"), normal_clear=("normal_clear", "mean"),
                 ess_frac=("ess_frac", "mean"), domain_auc=("domain_auc", "mean"), guard_rate=("guard", "mean")).reset_index()
    viol = df.assign(v=lambda x: x.risk > x.alpha).groupby(["target", "loss", "alpha", "method"]).v.mean().reset_index(name="violation_rate")
    summ = summ.merge(viol)
    summ.to_csv(out / "eval_summary.csv", index=False)
    logger.info("\n%s", summ[summ.loss == "study"].to_string())


if __name__ == "__main__":
    main()
