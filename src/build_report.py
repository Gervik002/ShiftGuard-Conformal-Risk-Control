"""Fill result tables into the report markdown and render the PDF."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT.parent / "_tools"
TGL = {"source": "In-dist.", "T3_mild": "T3 mild", "T1_rural_tele": "T1 rural tele", "T2_portable_icu": "T2 portable/ICU",
       "T4_extreme_photo": "T4 extreme photo", "T5_subtle_casemix": "T5 subtle case-mix", "T6_subtle_rural": "T6 subtle+rural"}
KEY = ["CRC (source)", "Weighted CRC", "ShiftGuard (ours)", "Few-label CRC (n=200)", "Oracle target CRC"]


def densenet_table() -> str:
    p = ROOT / "results" / "densenet121"
    s = pd.read_csv(p / "eval_summary.csv")
    s = s[(s.loss == "study") & (s.alpha == 0.10)]
    perf = json.loads((p / "performance.json").read_text())
    md = ["| Target | AUROC | " + " | ".join(m.replace(" (ours)", "*") for m in KEY) + " |",
          "|---|---|" + "---|" * len(KEY)]
    for t, lab in TGL.items():
        cells = []
        for m in KEY:
            r = s[(s.target == t) & (s.method == m)].iloc[0]
            cells.append(f"{r.risk_mean:.3f} / {r.violation_rate:.2f} / {100 * r.auto_clear:.1f}%")
        md.append(f"| {lab} | {perf[t]['auroc']:.3f} | " + " | ".join(cells) + " |")
    return ("Sel tabel = miss rate rata-rata / violation rate / auto-clear (study-miss, α = 0,10; 100 pengulangan; "
            "* = ShiftGuard).\n\n" + "\n".join(md) +
            "\n\nPola utama muncul lagi pada DenseNet-121: CRC (source) melanggar di T5/T6 (0,250 dan 0,212; pelanggaran 100%), "
            "dan guard aktif di T4. Bedanya, Weighted CRC tanpa margin kini **sedikit melampaui** α (0,109 dan 0,110; "
            "pelanggaran 80%) karena rasio densitas dari fitur DenseNet kurang akurat. Margin ESS milik ShiftGuard menutup "
            "selisih tersebut (0,090 dan 0,070; pelanggaran 15% dan 2%). Ini bukti langsung bahwa komponen margin diperlukan, "
            "bukan sekadar konservatisme tambahan.")


def main() -> None:
    t = json.loads((ROOT / "results" / "convnext_tiny" / "tables.json").read_text())
    md = (ROOT / "report" / "ShiftGuard-CXR_Laporan.md").read_text(encoding="utf8")
    cap = "\n\nSel: rata-rata ± sd atas 100 pengulangan; violation = P(risiko > α); auto-clear = % semua studi; normal-clear = % studi normal (ConvNeXt-Tiny)."
    rep = {
        "{{TABLE_PERF}}": "Tabel 1. Performa ConvNeXt-Tiny per domain (ECE = kalibrasi skor abnormal tingkat studi).\n\n" + t["perf"],
        "{{TABLE_STUDY_010}}": "Tabel 2. Kontrol study-miss, α = 0,10." + cap + "\n\n" + t["study_0.1"],
        "{{TABLE_SHIFT}}": "Tabel 3. Diagnostik shift yang dihitung ShiftGuard tanpa label (rata-rata 100 pengulangan).\n\n" + t["shift"],
        "{{TABLE_FINDING_020}}": "Tabel 4. Kontrol finding-level FNR, α = 0,20." + cap + "\n\n" + t["finding_0.2"],
        "{{TABLE_DENSENET}}": "Tabel 5. Replikasi dengan DenseNet-121. " + densenet_table(),
    }
    for k, v in rep.items():
        md = md.replace(k, v)
    out_md = ROOT / "report" / "ShiftGuard-CXR_Laporan_final.md"
    out_md.write_text(md, encoding="utf8")
    pdf = ROOT / "report" / "ShiftGuard-CXR_Laporan.pdf"
    subprocess.run([sys.executable, str(TOOLS / "md2pdf.py"), str(out_md), str(pdf)], check=True)


if __name__ == "__main__":
    main()
