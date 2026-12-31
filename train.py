"""Tahap offline: ablasi split, uji regularisasi, pemilihan model, evaluasi, penyimpanan."""
import json, os, sys, platform
import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report, ConfusionMatrixDisplay
from preprocessing import preprocess

SEED, SEEDS = 42, range(42, 52)
MODELS, REGS = ["NB", "SVM", "LR"], ["l1", "l2", "tanpa"]
PARAM = {"NB": [0.1, 0.5, 1.0], "SVM": [1e-4, 1e-3, 1e-2], "LR": [1e-4, 1e-3, 1e-2]}

def build(name, reg, p):
    """NB: l1/l2/tanpa = NORMALISASI TF-IDF. SVM & LR: regularisasi sebenarnya."""
    r = None if reg == "tanpa" else reg
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, max_df=0.95,
                          sublinear_tf=True, norm=r if name == "NB" else "l2")
    if name == "NB":
        clf = MultinomialNB(alpha=p)
    else:
        clf = SGDClassifier(loss="hinge" if name == "SVM" else "log_loss", penalty=r,
                            alpha=p, max_iter=2000, random_state=SEED)
    return Pipeline([("tfidf", vec), ("clf", clf)])

def split(df, test_size, seed):
    """Split per teks bersih: kalimat yang sama tidak pernah berada di dua sisi."""
    g = df.drop_duplicates("teks_bersih")
    a, _ = train_test_split(g.teks_bersih, test_size=test_size, stratify=g.intent, random_state=seed)
    m = df.teks_bersih.isin(set(a))
    return df[m], df[~m]

def score(df, test_size, name, reg, p):
    s = []
    for seed in SEEDS:
        a, b = split(df, test_size, seed)
        m = build(name, reg, p).fit(a.teks_bersih, a.intent)
        s.append(f1_score(b.intent, m.predict(b.teks_bersih), average="macro"))
    return np.mean(s), np.std(s)

def load(path):
    d = pd.read_csv(path)
    d["teks_bersih"] = d.teks.map(preprocess)
    return d[d.teks_bersih != ""].reset_index(drop=True)

def main():
    os.makedirs("models", exist_ok=True); os.makedirs("hasil", exist_ok=True)
    dev, test = load("data/dataset_intent_mahasiswa.csv"), load("data/data_uji_baru.csv")
    overlap = int(test.teks_bersih.isin(set(dev.teks_bersih)).sum())
    test = test[~test.teks_bersih.isin(set(dev.teks_bersih))]

    reg_rows = []
    for n in MODELS:
        for r in REGS:
            best = max(((*score(dev, .2, n, r, p), p) for p in PARAM[n]), key=lambda x: x[0])
            reg_rows.append(dict(model=n, regularisasi=r, param=best[2], macro_f1=best[0], std=best[1]))
    reg = pd.DataFrame(reg_rows); reg.to_csv("hasil/uji_regularisasi.csv", index=False)

    abl = []
    for n in MODELS:
        b = reg[reg.model == n].sort_values("macro_f1", ascending=False).iloc[0]
        for label, t in [("80:20", .2), ("70:30", .3), ("60:40", .4)]:
            mean, std = score(dev, t, n, b.regularisasi, b.param)
            abl.append(dict(model=n, split=label, macro_f1=mean, std=std))
    abl = pd.DataFrame(abl); abl.to_csv("hasil/ablasi_split.csv", index=False)

    win = reg.sort_values("macro_f1", ascending=False).iloc[0]
    model = build(win.model, win.regularisasi, win.param).fit(dev.teks_bersih, dev.intent)
    pred = model.predict(test.teks_bersih)
    res = dict(macro_f1=f1_score(test.intent, pred, average="macro"),
               akurasi=accuracy_score(test.intent, pred), n_test=len(test), dibuang_karena_sama=overlap)
    pd.DataFrame([res]).to_csv("hasil/hasil_evaluasi.csv", index=False)
    open("hasil/classification_report.txt", "w").write(classification_report(test.intent, pred, zero_division=0))
    test.assign(prediksi=pred)[test.intent != pred].to_csv("hasil/kesalahan.csv", index=False)
    ConfusionMatrixDisplay.from_predictions(test.intent, pred, xticks_rotation=45, cmap="Blues")
    plt.tight_layout(); plt.savefig("hasil/confusion_matrix.png", dpi=150)

    joblib.dump(model, "models/model_v1.joblib")
    json.dump(sorted(dev.intent.unique()), open("models/label_map.json", "w"))
    json.dump(dict(model=win.model, regularisasi=win.regularisasi, param=float(win.param), seed=SEED,
                   python=platform.python_version(), sklearn=sklearn.__version__),
              open("models/config.json", "w"), indent=2)
    print(reg.round(3).to_string(index=False)); print(abl.round(3).to_string(index=False))
    print("TERPILIH:", win.model, win.regularisasi, win.param, res)
    print(pd.read_csv("hasil/kesalahan.csv")[["teks", "intent", "prediksi"]].to_string(index=False))

if __name__ == "__main__":
    main()
