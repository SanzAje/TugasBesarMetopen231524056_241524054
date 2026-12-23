"""
DEMO Streamlit: probabilitas pertandingan berakhir KO/TKO.
Jalankan dulu:  python pilot.py --data data/data.csv
Lalu:           streamlit run app.py
Catatan: statistik fighter diambil dari pertandingan terakhirnya di dataset
(yaitu statistik SEBELUM pertandingan itu), jadi bisa tertinggal satu laga.
Keluaran = estimasi statistik, bukan prediksi pasti / saran taruhan / diagnosis medis.
"""
import joblib, numpy as np, pandas as pd, streamlit as st
from pilot import build_features, pick, DATE_COLS

st.set_page_config(page_title="Prediksi KO/TKO UFC", layout="centered")
st.title("Estimasi Probabilitas KO/TKO - UFC")
st.caption("Demo penelitian: model dilatih hanya dengan informasi pra-pertandingan. Bukan saran taruhan dan bukan diagnosis medis.")


@st.cache_resource
def load():
    b = joblib.load("model.joblib"); df = pd.read_csv(b["data"])
    d = pick(df.columns, DATE_COLS); df[d] = pd.to_datetime(df[d], errors="coerce")
    return b, df.sort_values(d).reset_index(drop=True), d


b, df, dcol = load(); cfg, cols, model = b["cfg"], b["cols"], b["model"]
p1, p2 = cfg["p1"], cfg["p2"]
name1 = pick(df.columns, [p1 + "fighter", p1 + "Fighter", p1 + "name"]); name2 = pick(df.columns, [p2 + "fighter", p2 + "Fighter", p2 + "name"])
stats = sorted(set(cfg["base"] + cfg["expo"] + cfg["offe"]))
fighters = sorted(set(df[name1].dropna()) | set(df[name2].dropna()))


def latest_stats(name):
    r1, r2 = df[df[name1] == name], df[df[name2] == name]
    c1 = r1.iloc[-1] if len(r1) else None; c2 = r2.iloc[-1] if len(r2) else None
    if c1 is None or (c2 is not None and c2[dcol] > c1[dcol]): row, p = c2, p2
    else: row, p = c1, p1
    return {s: row[p + s] for s in stats}, row[dcol]


c1, c2 = st.columns(2)
A = c1.selectbox("Fighter A", fighters, index=0); B = c2.selectbox("Fighter B", fighters, index=min(1, len(fighters) - 1))
extra = {}
if cfg["wc"]: extra[cfg["wc"]] = st.selectbox("Kelas berat", cfg["wc_cats"])
for c in cfg["nop"]:
    if c == cfg["wc"]: continue
    extra[c] = st.selectbox(c, [3, 5]) if "round" in c.lower() else float(st.checkbox(c))

if st.button("Hitung probabilitas", type="primary"):
    if A == B: st.warning("Pilih dua fighter berbeda.")
    else:
        sa, da = latest_stats(A); sb, db = latest_stats(B)
        row = {p1 + s: sa[s] for s in stats}; row.update({p2 + s: sb[s] for s in stats}); row.update(extra)
        X = build_features(pd.DataFrame([row]), cfg)[cols]
        p = float(model.predict_proba(X)[0, 1])
        st.metric("Probabilitas pertandingan berakhir KO/TKO", f"{p:.1%}")
        base = float(df["win_by"].astype(str).str.contains("KO", case=False).mean()) if "win_by" in df.columns else None
        if base: st.caption(f"Pembanding: proporsi KO/TKO historis di dataset sekitar {base:.1%}.")
        st.caption(f"Statistik terakhir: {A} (s.d. {da.date()}), {B} (s.d. {db.date()}).")
        st.subheader("Fitur yang paling berpengaruh secara global (model P1)")
        st.bar_chart(b["importance"].set_index("fitur")["importance"])
