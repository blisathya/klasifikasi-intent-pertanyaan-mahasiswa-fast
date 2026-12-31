# Project UAS NLP: Klasifikasi Intent Pertanyaan Mahasiswa FAST
Kelanjutan Project UTS (lihat README_UTS.md). I Gede Sathya Adi Wijaya, 2313231015.

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py
Model sudah tersedia di models/, tidak perlu melatih ulang.
Melatih ulang (opsional): python run_pipeline.py, python train.py, python retrain.py. Uji: python test_app.py

## Isi berkas
- preprocessing.py: preprocessing UTS, dipakai offline dan online
- run_pipeline.py: pipeline UTS (diperbaiki agar jalan di pandas 3)
- train.py: ablasi split, uji regularisasi, pelatihan, evaluasi
- inference.py, app.py: pemuatan model, validasi, prediksi, log, umpan balik
- retrain.py: perbaikan model dari umpan balik (v1 ke v2)
- data/: dataset UTS dan data_uji_baru.csv; hasil/: bukti evaluasi; logs/: log anonim
- models/: model_v1.joblib, model_v2.joblib (TF-IDF di dalamnya), label_map.json, config.json

## Contoh
Input "Cara isi KRS bagaimana?" menghasilkan intent tanya_krs. Input kosong menghasilkan peringatan.

## Catatan
- Data latih sintetis (UTS). Data uji baru dan contoh umpan balik di log dibuat dengan bantuan AI (simulasi).
- Contoh umpan balik dibuat setelah melihat kesalahan pada data uji, sehingga skor v2 cenderung terlalu tinggi.
- Pada baris NB, "l1/l2/tanpa" berarti normalisasi TF-IDF, bukan regularisasi.
- SVM dan LR dilatih dengan SGDClassifier (loss hinge dan log_loss).
- Muat hanya berkas .joblib dari repositori ini.

## Sumber, lisensi, versi
Model dilatih sendiri dari data sintetis untuk keperluan akademik. Pustaka: scikit-learn (BSD-3-Clause), Sastrawi (MIT), Streamlit (Apache-2.0). Versi demo: model_v2 (tag v2.0); model awal: model_v1. Perubahan v2: ditambah 5 koreksi simulasi. Laporan: LAPORAN_UAS.md. Perlu Python 3.12+.
