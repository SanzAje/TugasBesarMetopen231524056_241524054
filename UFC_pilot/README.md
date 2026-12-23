# Pilot & Demo: Prediksi KO/TKO UFC

1. Taruh dataset di `data/data.csv` (mis. Kaggle "UFC-Fight historical data", rajeevw/ufcdata, atau dataset lain).
2. `pip install -r requirements.txt`
3. `python pilot.py --data data/data.csv`  -> hasil di folder `results/` dan `model.joblib`
4. `streamlit run app.py`  -> demo di browser

Uji kode tanpa data asli: `python make_synthetic.py` lalu `python pilot.py --data data/synthetic.csv`
(data sintetis, hasilnya TIDAK bermakna).

## Wajib dicek saat memakai data asli
- Bagian CONFIG di `pilot.py` (nama kolom tanggal, target, awalan R_/B_, regex fitur).
- Script mencetak daftar fitur per skenario dan statistik "PAPARAN" yang terdeteksi.
  Pastikan tidak ada kolom hasil pertandingan target di dalam fitur (leakage).
- Pastikan statistik fighter di dataset adalah statistik SEBELUM pertandingan tersebut.
- Jika dataset tidak punya statistik serangan yang diterima (mis. avg_opp_*), script berhenti dan
  fitur paparan harus dihitung dari data per-pertandingan.

## Mengisi slide hasil di PPT
Setelah `pilot.py` selesai (folder `results/` terisi):
`pip install python-pptx pandas pillow`
`python fill_deck.py --deck Presentasi_Proposal_KO_TKO_UFC.pptx --results results --out Presentasi_FINAL.pptx`
Slide 10-13 terisi otomatis (tabel, grafik ROC, importance, dan kalimat kesimpulan).

## Sumber data yang dipakai pada hasil di folder results/
- `data/data.csv`: 5.144 pertandingan UFC (1993 s.d. 8 Juni 2019) dengan statistik rata-rata fighter. Berasal dari salinan di
  GitHub (rezan21/UFC-Prediction), yang tampaknya turunan dataset Kaggle "UFC-Fight historical data" (rajeevw/ufcdata).
  CEK dan cantumkan sumber aslinya serta lisensinya di proposal.
- Kolom `win_by` (metode kemenangan) digabung dari `raw_total_fight_data.csv` (data scraping ufcstats.com) di repo
  drew-000/4397-UFC-Method-Of-Victory, berdasarkan nama kedua fighter dan tanggal. 4.949 dari 5.144 baris cocok.
- Pemeriksaan pra-pertandingan: pada pertandingan ke-2 seorang fighter, `avg_SIG_STR_landed` sama dengan nilai pertandingan ke-1 saja
  (korelasi 0,9996 pada 357 kasus), jadi statistiknya dihitung sebelum pertandingan tersebut.
- Fitur "paparan serangan" = kolom `avg_opp_*` (rata-rata serangan lawan terhadap fighter, yaitu serangan yang diterima).
