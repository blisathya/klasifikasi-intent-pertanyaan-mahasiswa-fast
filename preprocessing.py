"""Preprocessing UTS (tidak diubah), dipakai bersama oleh tahap offline dan online."""
import re
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

STOPWORDS_ID = set([
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "atau", "juga", "akan", "sudah", "belum", "bisa", "ada", "tidak",
    "ya", "saya", "anda", "kamu", "kami", "kita", "mereka", "dia",
    "apa", "siapa", "dimana", "kapan", "bagaimana", "mengapa", "kenapa",
    "tolong", "mohon", "maaf", "halo", "permisi", "pak", "bu", "dong",
    "sekarang", "segera", "info", "cara", "gimana", "apakah"
])
stemmer = StemmerFactory().create_stemmer()
STOPWORDS_ID = STOPWORDS_ID.union(set(StopWordRemoverFactory().get_stop_words()))

@lru_cache(maxsize=4096)
def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|@\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS_ID and len(t) > 2]
    return " ".join(stemmer.stem(t) for t in tokens)
