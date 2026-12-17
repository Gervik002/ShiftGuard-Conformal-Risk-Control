"""Figures + markdown tables for the report. Usage: python src/make_figures.py --backbone convnext_tiny"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["CRC (source)", "CRC+UCB (source)", "Weighted CRC", "ShiftGuard (ours)", "Few-label CRC (n=200)", "Oracle target CRC"]
COL = dict(zip(ORDER, ["#d62728", "#ff9896", "#ff7f0e", "#1f77b4", "#2ca02c", "#7f7f7f"]))
TG = ["source", "T3_mild", "T1_rural_tele", "T2_portable_icu", "T4_extreme_photo", "T5_subtle_casemix", "T6_subtle_rural"]
TGL = {"source": "In-dist.", "T3_mild": "T3 mild", "T1_rural_tele": "T1 rural tele", "T2_portable_icu": "T2 portable/ICU",
       "T4_extreme_photo": "T4 extreme photo", "T5_subtle_casemix": "T5 subtle case-mix", "T6_subtle_rural": "T6 subtle+rural"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def examples(res, fig_dir):
    rows = [s for s in ["source", "T1_rural_tele", "T4_extreme_photo"] if (res / f"examples_{s}.npy").exists()]
    fig, ax = plt.subplots(len(rows), 6, figsize=(9, 1.6 * len(rows)))
    for r, s in enumerate(rows):
        x = np.load(res / f"examples_{s}.npy")
        for c in range(6):
            ax[r, c].imshow(x[c], cmap="gray", vmin=0, vmax=255)
            ax[r, c].axis("off")
        ax[r, 0].set_title(TGL.get(s, s), loc="left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_examples.png", bbox_inches="tight")
    plt.close()


def training(res, fig_dir):
    log = json.loads((res / "train_log.json").read_text())
    ep = [r["epoch"] + 1 for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    ax[0].plot(ep, [r["loss"] for r in log], "o-")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train BCE")
    ax[1].plot(ep, [r["val_auroc"] for r in log], "o-", color="C2")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val mean AUROC (source mix)")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_training.png", bbox_inches="tight")
    plt.close()


def risk_box(df, fig_dir, loss, alpha, name):
    d = df[(df.loss == loss) & (df.alpha == alpha)]
    fig, axs = plt.subplots(1, len(TG), figsize=(11, 3.0), sharey=True)
    for ax, t in zip(axs, TG):
        dd = d[d.target == t]
        data = [dd[dd.method == m].risk.values for m in ORDER]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False)
        for patch, m in zip(bp["boxes"], ORDER):
            patch.set_facecolor(COL[m])
            patch.set_alpha(0.8)
        ax.axhline(alpha, color="k", ls="--", lw=1)
        ax.set_title(TGL[t], fontsize=8.5)
        ax.set_xticks([])
    axs[0].set_ylabel("realized " + ("study miss rate" if loss == "study" else "finding FNR"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in ORDER]
    fig.legend(handles, ORDER, loc="lower center", ncol=6, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(fig_dir / name, bbox_inches="tight")
    plt.close()


def tradeoff(summ, fig_dir, loss, alpha, name):
    s = summ[(summ.loss == loss) & (summ.alpha == alpha)]
    fig, axs = plt.subplots(1, len(TG), figsize=(11, 2.8), sharey=True)
    for ax, t in zip(axs, TG):
        for m in ORDER:
            r = s[(s.target == t) & (s.method == m)]
            if len(r):
                ax.scatter(r.violation_rate, r.auto_clear * 100, color=COL[m], s=40, edgecolor="k", lw=0.4)
        ax.axvline(0.1, color="grey", ls=":", lw=1)
        ax.set_title(TGL[t], fontsize=8.5)
        ax.set_xlabel("violation rate P(risk>α)")
        ax.set_xlim(-0.05, 1.05)
    axs[0].set_ylabel("auto-clear (% studies)")
    plt.tight_layout()
    plt.savefig(fig_dir / name, bbox_inches="tight")
    plt.close()


def tables(res, summ):
    perf = json.loads((res / "performance.json").read_text())
    md = ["| Domain | mean AUROC | ECE (study-level) |", "|---|---|---|"]
    for k, v in perf.items():
        md.append(f"| {TGL.get(k, k)} | {v['auroc']:.4f} | {v['ece']:.4f} |")
    out = {"perf": "\n".join(md)}
    for loss, alpha in [("study", 0.05), ("study", 0.10), ("finding", 0.10), ("finding", 0.20)]:
        s = summ[(summ.loss == loss) & (summ.alpha == alpha)]
        md = ["| Target | Method | risk mean ± sd | violation | auto-clear % | normal-clear % |", "|---|---|---|---|---|---|"]
        for t in TG:
            for m in ORDER:
                r = s[(s.target == t) & (s.method == m)]
                if len(r):
                    r = r.iloc[0]
                    md.append(f"| {TGL[t]} | {m} | {r.risk_mean:.3f} ± {r.risk_sd:.3f} | {r.violation_rate:.2f} | "
                              f"{100 * r.auto_clear:.1f} | {100 * r.normal_clear:.1f} |")
        out[f"{loss}_{alpha}"] = "\n".join(md)
    sh = summ[(summ.method == "ShiftGuard (ours)") & (summ.loss == "study") & (summ.alpha == 0.10)]
    md = ["| Target | domain AUC | ESS fraction | guard rate |", "|---|---|---|---|"]
    for t in TG:
        r = sh[sh.target == t]
        if len(r):
            r = r.iloc[0]
            md.append(f"| {TGL[t]} | {r.domain_auc:.3f} | {r.ess_frac:.3f} | {r.guard_rate:.2f} |")
    out["shift"] = "\n".join(md)
    (res / "tables.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="convnext_tiny")
    a = ap.parse_args()
    res = ROOT / "results" / a.backbone
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    df = pd.read_csv(res / "eval_raw.csv")
    summ = pd.read_csv(res / "eval_summary.csv")
    examples(res, fig_dir)
    training(res, fig_dir)
    risk_box(df, fig_dir, "study", 0.10, "fig3_risk_study_a010.png")
    risk_box(df, fig_dir, "finding", 0.20, "fig4_risk_finding_a020.png")
    tradeoff(summ, fig_dir, "study", 0.10, "fig5_tradeoff_study_a010.png")
    for k, v in tables(res, summ).items():
        print(f"== {k}\n{v}\n")


if __name__ == "__main__":
    main()
