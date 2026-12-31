# LAPORAN PROJECT UAS

PEMROSESAN BAHASA ALAMI (MKP04)  

Klasifikasi Intent Pertanyaan Mahasiswa pada Layanan Informasi Akademik Fakultas Sains dan Teknologi  

Kelanjutan UTS: Pipeline NLP Offline dan Online  

I Gede Sathya Adi Wijaya  

NIM 2313231015 · Kelas IF23A  

Dosen: I Made Anom Mahartha Dinata, S.Kom., M.Kom.  

Program Studi Informatika, Fakultas Sains dan Teknologi  

Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar  

2026  

## 1. Masalah dan Kelanjutan UTS

Mahasiswa Fakultas Sains dan Teknologi sering menanyakan hal serupa tentang layanan akademik. Proyek ini mengenali intent pertanyaan (jadwal, nilai, KRS, beasiswa, dosen, administrasi, lainnya) agar dapat diarahkan ke jawaban yang sesuai. Topik dan pengguna tetap sama dengan UTS.

| Bagian | UTS | UAS |
|---|---|---|
| Data, preprocessing, TF-IDF | Selesai | Dipakai kembali |
| Pembagian data | Acak stratified | Per teks bersih unik |
| Model dan evaluasi | Belum | NB, SVM, LR |
| Aplikasi, log, umpan balik | Belum | Streamlit |

Perbaikan utama: dari 280 pertanyaan hanya 105 teks bersih yang unik. Pada split UTS, 35 dari 42 data uji juga muncul di data latih, sehingga split tersebut tidak layak untuk evaluasi. Skrip UTS juga disesuaikan agar berjalan pada pandas 3, dengan hasil split dan 336 fitur yang sama.

## 2. Pipeline Offline

![pipeline_offline.png](hasil/pipeline_offline.png)

- Data latih: 280 pertanyaan sintetis dari UTS, 40 per kelas, tanpa nilai kosong dan tanpa data pribadi.
- Preprocessing: case folding, pembersihan, tokenisasi, stopword removal, stemming Sastrawi.
- Fitur: TF-IDF unigram dan bigram (min_df=2, max_df=0,95), di-fit hanya pada data latih.
- Validation: rata-rata macro-F1 dari 10 split (seed 42–51); kalimat bersih yang sama tidak melintasi split.
- Data uji: 35 pertanyaan baru (5 per kelas), disusun dengan bantuan AI.

### 2.1 Uji Regularisasi (validation 80:20)

| Model | L1 | L2 | Tanpa |
|---|---|---|---|
| NB | 0,546 | 0,541 | 0,468 |
| SVM | 0,742 | 0,676 | 0,665 |
| LR | 0,756 | 0,676 | 0,691 |

Pada Naive Bayes, L1/L2/tanpa adalah normalisasi vektor TF-IDF karena MultinomialNB tidak memiliki regularisasi L1/L2. SVM dan Logistic Regression (LR) dilatih dengan SGDClassifier (loss hinge dan log_loss).

### 2.2 Ablasi Split Data

| Model | 80:20 | 70:30 | 60:40 |
|---|---|---|---|
| NB | 0,546 ± 0,076 | 0,575 ± 0,094 | 0,582 ± 0,079 |
| SVM | 0,742 ± 0,128 | 0,769 ± 0,089 | 0,757 ± 0,038 |
| LR | 0,756 ± 0,110 | 0,782 ± 0,073 | 0,762 ± 0,047 |

Perbedaan antar-rasio lebih kecil daripada atau sebanding dengan simpangan bakunya, sehingga tidak ada rasio yang jelas paling unggul. LR dengan L1 dipilih (0,756), sedikit di atas SVM L1 (0,742). Selisih ini kecil dibanding variasi antar-split.

### 2.3 Evaluasi pada Data Uji

Model terpilih (LR L1, alpha 0,001) dilatih pada seluruh 280 data dan memperoleh macro-F1 0,840 serta akurasi 0,829 pada 35 data uji.

![confusion_matrix.png](hasil/confusion_matrix.png)

Berkas tersimpan: models/model_v1.joblib (TF-IDF dan model), model_v2.joblib, label_map.json, config.json (seed dan versi), serta preprocessing.py.

## 3. Pipeline Online

![pipeline_online.png](hasil/pipeline_online.png)

- Muat: app.py memuat model versi terbaru dari folder models/ tanpa fit ulang.
- Validasi: menolak input kosong, lebih dari 300 karakter, atau tanpa kata yang dapat diproses.
- Inferensi: preprocessing yang sama, lalu menampilkan intent, jawaban singkat, keyakinan, dan waktu respons. Input tanpa fitur dikenal ditandai tidak_dikenali.
- Log: logs/log_demo.csv tanpa identitas; email dan deretan lima angka atau lebih disamarkan.
- Umpan balik: pengguna memilih intent yang benar, disimpan pada baris log yang sama.

## 4. Pengujian dan Perbaikan

| Kasus salah (model v1, data uji) | Benar | Prediksi |
|---|---|---|
| Kapan wisuda periode berikutnya digelar? | tanya_jadwal | lainnya |
| Hasil ujian Statistika sudah keluar belum? | tanya_nilai | tanya_jadwal |
| Ada bantuan biaya kuliah untuk mahasiswa kurang mampu? | tanya_beasiswa | lainnya |
| Pendaftaran KIP Kuliah masih dibuka? | tanya_beasiswa | lainnya |
| Siapa yang mengajar Kecerdasan Buatan? | tanya_dosen | lainnya |
| Saya mau minta surat aktif kuliah untuk orang tua | tanya_administrasi | lainnya |

Dugaan penyebab: kata kunci pada pertanyaan baru (misalnya wisuda, KIP, bantuan, atau surat aktif dalam susunan lain) jarang atau tidak ada pada data latih, dan stopword removal serta stemming menyisakan sedikit fitur. Akibatnya model sering jatuh ke kelas lainnya.

Waktu respons dari 6 percobaan: rata-rata 26.9 ms (minimum 2.8 ms, maksimum 88.2 ms) pada lingkungan uji; dapat berbeda di komputer lain.

### 4.1 Satu Siklus Umpan Balik

Percobaan simulasi mencatat kegagalan, koreksi disimpan, lalu retrain.py melatih model_v2 secara offline.

| Input | Sebelum (v1) | Sesudah (v2) |
|---|---|---|
| Bantuan biaya untuk mahasiswa tidak mampu ada? | lainnya (55%) | tanya_beasiswa (50%) |
| Apakah KIP masih menerima pendaftar? | lainnya (21%) | tanya_beasiswa (50%) |
| Siapa yang mengajar Jaringan Komputer? | lainnya (25%) | tanya_dosen (20%) |
| Saya perlu surat aktif kuliah | tanya_jadwal (17%) | tanya_administrasi (57%) |
| Tanggal wisuda sudah ditentukan? | lainnya (40%) | tanya_jadwal (41%) |

| Data uji | v1 | v2 |
|---|---|---|
| Macro-F1 | 0,840 | 0,971 |
| Jumlah salah | 6 | 1 |

Catatan penting: contoh umpan balik disusun dengan bantuan AI setelah kesalahan pada data uji diketahui. Karena itu skor v2 cenderung terlalu tinggi dan bukan perkiraan kinerja pada data baru. Evaluasi yang sah memerlukan data uji yang belum pernah dilihat.

## 5. Kesimpulan dan Sumber

Pipeline offline dan online berjalan dari data sampai umpan balik. Keterbatasan: data sintetis dengan banyak pengulangan, hanya 105 teks bersih unik, data uji kecil buatan AI, dan umpan balik masih simulasi. Pengembangan berikutnya: mengumpulkan pertanyaan asli mahasiswa dengan persetujuan.

- Sumber data: dataset sintetis UTS dan data_uji_baru.csv. Model dilatih sendiri.
- Pustaka: scikit-learn (BSD-3-Clause), Sastrawi (MIT), Streamlit (Apache-2.0).
- Bantuan AI: Claude membantu kode, data uji, simulasi umpan balik, dan draf laporan.
- Verifikasi: jalankan python train.py, python retrain.py, dan python test_app.py, lalu cocokkan dengan folder hasil/.
- Repositori: [ISI TAUTAN GITHUB]

## Referensi

Jurafsky, D., & Martin, J. H. (2023). Speech and Language Processing (3rd ed. draft). https://web.stanford.edu/~jurafsky/slp3/

Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.

Sastrawi. (n.d.). PySastrawi. https://github.com/har07/PySastrawi