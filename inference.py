"""Tahap online: muat model, validasi, prediksi, dan catat log anonim. Tidak ada fit ulang."""
import csv, json, os, re, time, uuid
from datetime import datetime
import joblib
from preprocessing import preprocess

LOG = "logs/log_demo.csv"
KOLOM = ["id", "waktu", "versi_model", "teks", "prediksi", "keyakinan", "respons_ms", "koreksi"]

def versi_terbaru():
    return "v2" if os.path.exists("models/model_v2.joblib") else "v1"

def muat(versi=None):
    versi = versi or versi_terbaru()
    return versi, joblib.load(f"models/model_{versi}.joblib")

def validasi(teks):
    if not teks or not teks.strip():
        return "Pertanyaan masih kosong."
    if len(teks) > 300:
        return "Pertanyaan terlalu panjang (maksimal 300 karakter)."
    if not preprocess(teks):
        return "Tidak ada kata yang dapat dikenali. Tulis pertanyaan yang lebih jelas."
    return None

def prediksi(model, teks):
    t = time.perf_counter()
    x = preprocess(teks)
    if model.named_steps["tfidf"].transform([x]).nnz == 0:
        label, yakin = "tidak_dikenali", 0.0
    else:
        p = model.predict_proba([x])[0]
        label, yakin = model.classes_[p.argmax()], float(p.max())
    return label, yakin, (time.perf_counter() - t) * 1000

def baca_log():
    if not os.path.exists(LOG):
        return []
    with open(LOG, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def _tulis(rows):
    os.makedirs("logs", exist_ok=True)
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KOLOM); w.writeheader(); w.writerows(rows)

def catat(versi, teks, label, yakin, ms):
    aman = re.sub(r"\S+@\S+|\d{5,}", "[disamarkan]", teks)
    i = uuid.uuid4().hex[:8]
    _tulis(baca_log() + [dict(zip(KOLOM, [i, datetime.now().isoformat(timespec="seconds"),
           versi, aman, label, round(yakin, 3), round(ms, 2), ""]))])
    return i

def koreksi(i, label):
    rows = baca_log()
    for r in rows:
        if r["id"] == i:
            r["koreksi"] = label
    _tulis(rows)
