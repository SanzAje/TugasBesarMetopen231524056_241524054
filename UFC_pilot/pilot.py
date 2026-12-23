"""
PILOT: Prediksi KO/TKO UFC (B0 vs B1 vs P1)  -  Modul Metodologi Penelitian
Jalankan:  python pilot.py --data data/data.csv
Output   :  results/ (tabel + grafik) dan model.joblib (untuk app.py)

PENTING: cek bagian CONFIG dan baca daftar kolom yang dicetak script,
karena nama kolom tiap dataset UFC berbeda.
"""
import argparse, os, re, warnings
import numpy as np, pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss, accuracy_score, precision_score, recall_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

# ======================= CONFIG (SESUAIKAN) =======================
SEED = 42
DATE_COLS = ["date", "Date"]                       # kolom tanggal pertandingan
TARGET_COLS = ["win_by", "Finish", "finish"]       # kolom metode kemenangan
PREFIX_PAIRS = [("R_", "B_"), ("Red", "Blue")]     # awalan kolom fighter merah/biru
NOPREFIX_COLS = ["weight_class", "WeightClass", "no_of_rounds", "NumberOfRounds", "title_bout", "TitleBout"]
# Nama statistik (tanpa awalan R_/B_) yang masuk BASELINE (karakteristik umum fighter)
BASELINE_RE = r"(?i)^(age|height_?cms|reach_?cms|weight_?lbs|wins|losses|draw|total_rounds_fought|total_title_bouts|current_(win|lose)_streak|longest_win_streak)"
# Statistik PAPARAN SERANGAN = serangan yang DITERIMA (rata-rata serangan lawan terhadap fighter)
EXPOSURE_RE = r"(?i)(^avg_opp_|absorb)"
# Statistik OFENSIF fighter sendiri (dipakai sebagai "fitur lawan" pada P1)
OFFENSE_RE = r"(?i)^avg_(?!opp)"
# Kolom yang PASTI bocor (informasi hasil pertandingan target); tidak boleh jadi fitur
LEAK_RE = r"(?i)(finish|round_time|fight_time|total_fight|win_by$|winner|result|method|detail|odds)"
# ==================================================================
N_ROLLING_FOLDS, N_BOOT = 6, 1000


def pick(cols, cands):
    for c in cands:
        if c in cols: return c
    return None


def detect_prefix(df):
    for p1, p2 in PREFIX_PAIRS:
        if sum(c.startswith(p1) for c in df.columns) > 5 and sum(c.startswith(p2) for c in df.columns) > 5:
            return p1, p2
    raise SystemExit("Awalan kolom R_/B_ tidak ditemukan. Ubah PREFIX_PAIRS di CONFIG.")


def paired_stats(df, p1, p2):
    """Nama statistik numerik yang ada pada kedua fighter."""
    s1 = {c[len(p1):] for c in df.columns if c.startswith(p1)}
    s2 = {c[len(p2):] for c in df.columns if c.startswith(p2)}
    out = []
    for s in sorted(s1 & s2):
        if re.search(LEAK_RE, s): continue
        if pd.api.types.is_numeric_dtype(df[p1 + s]) and pd.api.types.is_numeric_dtype(df[p2 + s]):
            out.append(s)
    return out


def build_cfg(df):
    p1, p2 = detect_prefix(df)
    stats = paired_stats(df, p1, p2)
    base = [s for s in stats if re.search(BASELINE_RE, s) and not re.search(EXPOSURE_RE, s)]
    expo = [s for s in stats if re.search(EXPOSURE_RE, s)]
    offe = [s for s in stats if re.search(OFFENSE_RE, s)]
    nop = [c for c in NOPREFIX_COLS if c in df.columns]
    wc = pick(df.columns, ["weight_class", "WeightClass"])
    cats = sorted(df[wc].dropna().astype(str).unique()) if wc else []
    return dict(p1=p1, p2=p2, base=base, expo=expo, offe=offe, nop=nop, wc=wc, wc_cats=cats)


def build_features(df, cfg):
    X = {}
    for s in sorted(set(cfg["base"] + cfg["expo"] + cfg["offe"])):
        a, b = df[cfg["p1"] + s].astype(float), df[cfg["p2"] + s].astype(float)
        X[s + "__sum"] = a + b            # simetris: tidak bergantung corner merah/biru
        X[s + "__absdiff"] = (a - b).abs()
    for c in cfg["nop"]:
        if c == cfg["wc"]:
            X[c] = df[c].astype(str).map({k: i for i, k in enumerate(cfg["wc_cats"])}).astype(float)
        else:
            X[c] = pd.to_numeric(df[c].astype(float) if df[c].dtype == bool else df[c], errors="coerce")
    return pd.DataFrame(X, index=df.index)


def scenario_cols(X, cfg):
    def cols(stats): return [c for c in X.columns if any(c.startswith(s + "__") for s in stats)]
    nop = [c for c in cfg["nop"] if c in X.columns]
    B1 = cols(cfg["base"]) + nop
    P1x = B1 + cols(cfg["expo"])
    P1 = B1 + cols(cfg["expo"]) + cols(cfg["offe"])
    dedup = lambda L: list(dict.fromkeys(L))
    return {"B1": dedup(B1), "P1x (B1+paparan)": dedup(P1x), "P1 (B1+paparan+ofensif)": dedup(P1)}


def make_models():
    return {
        "LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=SEED)),
        "HistGB": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, class_weight="balanced", random_state=SEED),
    }


def best_threshold(y, p):
    ts = np.linspace(0.1, 0.9, 81)
    return ts[int(np.argmax([f1_score(y, p >= t) for t in ts]))]


def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p), F1=f1_score(y, yh), Precision=precision_score(y, yh, zero_division=0),
                Recall=recall_score(y, yh), Accuracy=accuracy_score(y, yh), Brier=brier_score_loss(y, p))


def main(a):
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(a.data)
    dcol, tcol = pick(df.columns, DATE_COLS), pick(df.columns, TARGET_COLS)
    if not dcol or not tcol: raise SystemExit(f"Kolom tanggal/target tidak ditemukan. Kolom ada: {list(df.columns)[:40]}")
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    m = df[tcol].astype(str)
    valid = m.str.contains(r"KO|SUB|DEC", case=False, regex=True)      # buang DQ, overturned, NC, draw
    df = df[valid & df[dcol].notna()].copy()
    df["is_ko_tko"] = df[tcol].astype(str).str.contains(r"KO", case=False, regex=True).astype(int)
    df = df.sort_values(dcol).reset_index(drop=True)
    cfg = build_cfg(df)
    X = build_features(df, cfg); y = df["is_ko_tko"].values
    sc = scenario_cols(X, cfg)

    print(f"\nSampel setelah filter: {len(df)} | base rate KO/TKO: {y.mean():.3f}")
    print(f"Rentang tanggal: {df[dcol].min().date()} s.d. {df[dcol].max().date()}")
    print(f"Awalan: {cfg['p1']} / {cfg['p2']}")
    for k, v in sc.items(): print(f"  {k}: {len(v)} fitur")
    print("  Statistik PAPARAN terdeteksi:", cfg["expo"] or "TIDAK ADA -> ubah EXPOSURE_RE / hitung dari data per-laga")
    print("  >>> CEK DAFTAR INI: pastikan tidak ada kolom hasil pertandingan target (leakage).\n")
    if not cfg["expo"]: raise SystemExit("Fitur paparan serangan tidak ada di dataset ini; lihat README.")

    # ---------- split temporal 70/15/15 ----------
    n = len(df); i1, i2 = int(.70 * n), int(.85 * n)
    tr, va, te = slice(0, i1), slice(i1, i2), slice(i2, n)
    print(f"Train {i1} | Val {i2 - i1} | Test {n - i2}  (menurut tanggal)")
    print(f"Test mulai {df[dcol].iloc[i2].date()}")

    rows, preds = [], {}
    base_p = y[tr].mean()
    rows.append(dict(Skenario="B0 prior rate", Model="-", **metrics(y[te], np.full(n - i2, base_p), 0.5)))
    for sname, cols in sc.items():
        for mname, model in make_models().items():
            model.fit(X.iloc[tr][cols], y[tr])
            pv, pt = model.predict_proba(X.iloc[va][cols])[:, 1], model.predict_proba(X.iloc[te][cols])[:, 1]
            thr = best_threshold(y[va], pv)
            preds[(sname, mname)] = (model, pt)
            rows.append(dict(Skenario=sname, Model=mname, **metrics(y[te], pt, thr)))
    res = pd.DataFrame(rows).round(4); res.to_csv("results/metrics_test_temporal.csv", index=False)
    print("\n=== Hasil test set temporal ===\n", res.to_string(index=False))
    maj = max(y[te].mean(), 1 - y[te].mean()); print(f"\nAccuracy majority-class di test: {maj:.4f} (bandingkan dengan Accuracy model)")
    summ = dict(n_total=int(n), base_rate=float(y.mean()), majority_acc=float(maj))

    # ---------- RQ1: paired bootstrap dAUC (P1 vs B1) ----------
    P1n = "P1 (B1+paparan+ofensif)"; rng = np.random.default_rng(SEED); out = []
    for mname in make_models():
        pb, pp = preds[("B1", mname)][1], preds[(P1n, mname)][1]; yt = y[te]; d = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(yt), len(yt))
            if yt[idx].min() == yt[idx].max(): continue
            d.append(roc_auc_score(yt[idx], pp[idx]) - roc_auc_score(yt[idx], pb[idx]))
        d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
        out.append(dict(Model=mname, dAUC=roc_auc_score(yt, pp) - roc_auc_score(yt, pb), CI95_low=lo, CI95_high=hi, p_one_sided=(d <= 0).mean()))
    rq1 = pd.DataFrame(out).round(4); rq1.to_csv("results/rq1_delta_auc_bootstrap.csv", index=False)
    print("\n=== RQ1: dROC-AUC (P1 - B1) paired bootstrap ===\n", rq1.to_string(index=False))
    h = rq1[rq1.Model == "HistGB"].iloc[0]
    summ.update(dauc=float(h.dAUC), ci_lo=float(h.CI95_low), ci_hi=float(h.CI95_high), p_boot=float(h.p_one_sided))
    hl = rq1[rq1.Model == "LogReg"].iloc[0]; summ.update(dauc_lr=float(hl.dAUC), ci_lo_lr=float(hl.CI95_low), ci_hi_lr=float(hl.CI95_high))
    summ.update(test_start=str(df[dcol].iloc[i2].date()), n_train=int(i1), n_val=int(i2 - i1), n_test=int(n - i2))

    # ---------- RQ1 tambahan: rolling-origin + Wilcoxon ----------
    from scipy.stats import wilcoxon
    chunks = np.array_split(np.arange(n), N_ROLLING_FOLDS + 4); d_fold = []
    for k in range(N_ROLLING_FOLDS):
        trn = np.concatenate(chunks[:4 + k]); tst = chunks[4 + k]
        if len(set(y[tst])) < 2: continue
        aucs = {}
        for sname in ["B1", P1n]:
            mdl = make_models()["HistGB"].fit(X.iloc[trn][sc[sname]], y[trn])
            aucs[sname] = roc_auc_score(y[tst], mdl.predict_proba(X.iloc[tst][sc[sname]])[:, 1])
        d_fold.append(dict(fold=k + 1, AUC_B1=aucs["B1"], AUC_P1=aucs[P1n], dAUC=aucs[P1n] - aucs["B1"]))
    fd = pd.DataFrame(d_fold).round(4); fd.to_csv("results/rolling_origin_folds.csv", index=False)
    print("\n=== Rolling-origin (HistGB) ===\n", fd.to_string(index=False))
    if len(fd) >= 6 and fd["dAUC"].abs().sum() > 0:
        st, p = wilcoxon(fd["dAUC"], alternative="greater"); print(f"Wilcoxon (P1>B1, {len(fd)} fold): p = {p:.4f}"); summ["wilcoxon_p"] = float(p)
    print(f"Rata-rata dAUC = {fd['dAUC'].mean():.4f}, SD = {fd['dAUC'].std():.4f}")
    summ.update(n_folds=int(len(fd)), roll_mean=float(fd["dAUC"].mean()), roll_sd=float(fd["dAUC"].std()))

    # ---------- RQ2: acak vs temporal ----------
    cols = sc[P1n]
    Xtr, Xte, ytr, yte = train_test_split(X[cols], y, test_size=0.15, stratify=y, random_state=SEED)
    mdl = make_models()["HistGB"].fit(Xtr, ytr)
    auc_rand = roc_auc_score(yte, mdl.predict_proba(Xte)[:, 1]); auc_temp = roc_auc_score(y[te], preds[(P1n, "HistGB")][1])
    print(f"\n=== RQ2: ROC-AUC P1/HistGB  acak = {auc_rand:.4f} | temporal = {auc_temp:.4f} | selisih = {auc_rand - auc_temp:+.4f}")
    pd.DataFrame([dict(acak=auc_rand, temporal=auc_temp)]).round(4).to_csv("results/rq2_random_vs_temporal.csv", index=False)
    summ.update(auc_random=float(auc_rand), auc_temporal=float(auc_temp))

    # ---------- Uji kewarasan: shuffled label ----------
    ysh = np.random.default_rng(SEED).permutation(y[tr])
    msh = make_models()["HistGB"].fit(X.iloc[tr][cols], ysh)
    shuf = roc_auc_score(y[te], msh.predict_proba(X.iloc[te][cols])[:, 1]); summ["shuffled_auc"] = float(shuf)
    print(f"Shuffled-label test AUC = {shuf:.4f} (harus sekitar 0,5)")

    # ---------- RQ3: permutation importance ----------
    model = preds[(P1n, "HistGB")][0]
    pi = permutation_importance(model, X.iloc[te][cols], y[te], scoring="roc_auc", n_repeats=10, random_state=SEED)
    imp = pd.DataFrame({"fitur": cols, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv("results/rq3_permutation_importance.csv", index=False); print("\n=== RQ3: 10 fitur teratas ===\n", imp.head(10).round(4).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    plt.figure(figsize=(5, 4))
    for sname in ["B1", P1n]:
        fpr, tpr, _ = roc_curve(y[te], preds[(sname, "HistGB")][1]); plt.plot(fpr, tpr, label=f"{sname} (AUC={roc_auc_score(y[te], preds[(sname, 'HistGB')][1]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=8); plt.title("ROC test temporal (HistGB)"); plt.tight_layout(); plt.savefig("results/roc.png", dpi=150); plt.close()
    top = imp.head(12)[::-1]; plt.figure(figsize=(6, 4)); plt.barh(top["fitur"], top["importance"]); plt.xlabel("Penurunan ROC-AUC saat diacak"); plt.title("Permutation importance (P1)"); plt.tight_layout(); plt.savefig("results/importance.png", dpi=150); plt.close()
    # ---------- simpan model untuk demo (dilatih di train+val; test tetap terpisah untuk evaluasi di atas) ----------
    final = make_models()["HistGB"].fit(X.iloc[:i2][cols], y[:i2])
    joblib.dump(dict(model=final, cols=cols, cfg=cfg, data=a.data, importance=imp.head(15)), "model.joblib")
    import json; json.dump(summ, open("results/summary.json", "w"), indent=1)
    print("\nSelesai. Lihat folder results/ dan jalankan: streamlit run app.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/data.csv"); main(ap.parse_args())
