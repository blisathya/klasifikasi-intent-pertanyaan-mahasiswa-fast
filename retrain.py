"""Perbaikan offline: tambahkan koreksi pengguna, latih model_v2, bandingkan pada data uji."""
import joblib, pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, accuracy_score
from inference import baca_log
from preprocessing import preprocess
from train import load

dev, test = load("data/dataset_intent_mahasiswa.csv"), load("data/data_uji_baru.csv")
fb = pd.DataFrame([{"teks": r["teks"], "intent": r["koreksi"]} for r in baca_log() if r["koreksi"]])
if fb.empty:
    raise SystemExit("Belum ada umpan balik.")
fb["teks_bersih"] = fb.teks.map(preprocess)
fb = fb[~fb.teks_bersih.isin(set(test.teks_bersih))].drop_duplicates("teks_bersih", keep="last")
data = pd.concat([dev, fb])
v1 = joblib.load("models/model_v1.joblib")
v2 = clone(v1).fit(data.teks_bersih, data.intent)
rows = []
for nama, m in [("v1", v1), ("v2", v2)]:
    p = m.predict(test.teks_bersih)
    rows.append(dict(model=nama, macro_f1=f1_score(test.intent, p, average="macro"),
                     akurasi=accuracy_score(test.intent, p), salah=int((p != test.intent).sum())))
joblib.dump(v2, "models/model_v2.joblib")
fb[["teks", "intent"]].to_csv("hasil/umpan_balik_dipakai.csv", index=False)
pd.DataFrame(rows).to_csv("hasil/sebelum_sesudah.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
