"""
Isi slide hasil (slide 10-13) pada PPT dari folder results/ hasil pilot.py.
Pakai:  python fill_deck.py --deck Presentasi_Proposal_KO_TKO_UFC.pptx --results results --out Presentasi_FINAL.pptx
Butuh:  pip install python-pptx pandas
Script hanya MENGISI angka dari hasil eksperimen yang sungguh dijalankan; kalimat kesimpulan
disusun otomatis dari angka itu. Baca dan sesuaikan kalimatnya sebelum presentasi.
"""
import argparse, json, os
import pandas as pd
from pptx import Presentation
from pptx.util import Emu


def c(v, d=3, sign=False):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace(".", ",")


def set_cell(cell, text):
    p = cell.text_frame.paragraphs[0]
    if p.runs: p.runs[0].text = text
    else: p.add_run().text = text


def replace_tokens(shape, tokens):
    frames = []
    if shape.has_text_frame: frames.append(shape.text_frame)
    if getattr(shape, "has_table", False) and shape.has_table:
        for r in shape.table.rows:
            for cell in r.cells: frames.append(cell.text_frame)
    for tf in frames:
        for p in tf.paragraphs:
            for r in p.runs:
                for k, v in tokens.items():
                    if k in r.text: r.text = r.text.replace(k, v)


def main(a):
    R = a.results; S = json.load(open(os.path.join(R, "summary.json")))
    m = pd.read_csv(os.path.join(R, "metrics_test_temporal.csv"))
    imp = pd.read_csv(os.path.join(R, "rq3_permutation_importance.csv"))
    top3 = ", ".join(imp["fitur"].head(3).str.replace("__sum", "").str.replace("__absdiff", " (selisih)"))
    dauc, lo, hi = S["dauc"], S["ci_lo"], S["ci_hi"]; diff2 = S["auc_random"] - S["auc_temporal"]
    fd = pd.read_csv(os.path.join(R, "rolling_origin_folds.csv")); pos, nf = int((fd["dAUC"] > 0).sum()), len(fd)
    wp = c(S["wilcoxon_p"], 3) if "wilcoxon_p" in S else "-"
    rq1 = (f"P1 meningkatkan ROC-AUC sebesar {c(dauc)} dibanding B1 (CI 95% {c(lo)} s.d. {c(hi)}, tidak mencakup 0)." if lo > 0
           else f"Peningkatan belum terbukti: selisih ROC-AUC {c(dauc, sign=True)} (CI 95% {c(lo)} s.d. {c(hi)} mencakup 0); positif di {pos} dari {nf} fold rolling-origin (Wilcoxon p = {wp}). Pada LogReg selisihnya {c(S['dauc_lr'], sign=True)}.")
    rq2 = (f"Skor turun {c(diff2)} dari split acak ke split temporal: evaluasi acak terlalu optimistis." if diff2 > 0.01
           else f"Skor temporal tidak lebih rendah dari acak (selisih {c(diff2, sign=True)}); perlu dicek lagi." if diff2 < -0.01
           else f"Skor acak dan temporal hampir sama (selisih {c(diff2, sign=True)}).")
    tokens = {"{DAUC}": c(dauc, sign=True), "{CI_LO}": c(lo), "{CI_HI}": c(hi), "{MAJ}": f"{S['majority_acc']*100:.1f}%".replace(".", ","),
              "{NFOLD}": str(S.get("n_folds", "-")), "{ROLL_MEAN}": c(S["roll_mean"], sign=True) if "roll_mean" in S else "-", "{ROLL_SD}": c(S["roll_sd"]) if "roll_sd" in S else "-",
              "{WILC_P}": c(S["wilcoxon_p"], 4) if "wilcoxon_p" in S else "-", "{SHUF}": c(S["shuffled_auc"]), "{AUC_RAND}": c(S["auc_random"]), "{AUC_TEMP}": c(S["auc_temporal"]),
              "{RQ2_DIFF}": c(diff2, sign=True), "{DAUC_LR}": c(S.get("dauc_lr", 0), sign=True), "{TEST_START}": S.get("test_start", "-"), "{N_TEST}": str(S.get("n_test", "-")), "{POSFOLD}": f"{pos} dari {nf}", "{RQ1_VERDICT}": rq1, "{RQ2_VERDICT}": rq2, "{RQ3_VERDICT}": f"Fitur paling berpengaruh: {top3}."}
    prs = Presentation(a.deck)
    rows = {("B0", "prior rate"): lambda d: d[d.Skenario.str.startswith("B0")], ("B1", "LogReg"): lambda d: d[(d.Skenario == "B1") & (d.Model == "LogReg")],
            ("P1", "LogReg"): lambda d: d[d.Skenario.str.startswith("P1 (") & (d.Model == "LogReg")], ("B1", "HistGB"): lambda d: d[(d.Skenario == "B1") & (d.Model == "HistGB")],
            ("P1", "HistGB"): lambda d: d[d.Skenario.str.startswith("P1 (") & (d.Model == "HistGB")]}
    for sl in prs.slides:
        for sh in list(sl.shapes):
            if getattr(sh, "has_table", False) and sh.has_table and sh.table.cell(0, 2).text.strip() == "ROC-AUC":
                for i, (k, f) in enumerate(rows.items(), start=1):
                    r = f(m).iloc[0]
                    for j, col in enumerate(["ROC_AUC", "PR_AUC", "F1", "Accuracy"], start=2): set_cell(sh.table.cell(i, j), c(r[col]))
            if sh.has_text_frame and sh.text_frame.text.strip() in ("[[ROC]]", "[[IMP]]"):
                img = "roc.png" if "ROC" in sh.text_frame.text else "importance.png"; path = os.path.join(R, img)
                from PIL import Image
                w, h = Image.open(path).size; sc = min(sh.width / w, sh.height / h)
                pw, ph = int(w * sc), int(h * sc)
                sl.shapes.add_picture(path, sh.left + (sh.width - pw) // 2, sh.top + (sh.height - ph) // 2, pw, ph)
                sh.text_frame.text = ""
            replace_tokens(sh, tokens)
        if sl.has_notes_slide:
            for p in sl.notes_slide.notes_text_frame.paragraphs:
                for r in p.runs:
                    for k, v in tokens.items():
                        if k in r.text: r.text = r.text.replace(k, v)
    prs.save(a.out); print("Tersimpan:", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--deck", required=True); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="Presentasi_FINAL.pptx"); main(ap.parse_args())
