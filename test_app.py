"""Uji otomatis aplikasi: python test_app.py"""
import os, shutil
from streamlit.testing.v1 import AppTest
import inference as inf
asli = open(inf.LOG, "rb").read() if os.path.exists(inf.LOG) else None
try:
    for teks in ["Kapan jadwal kuliah dibagikan?", "Cara isi KRS bagaimana?", "qwerty zzz", "", "???"]:
        at = AppTest.from_file("app.py", default_timeout=60).run()
        at.text_input[0].input(teks); at.button[0].click().run()
        assert not at.exception, at.exception
        print(repr(teks), "->", [w.value for w in at.warning] or [s.value for s in at.subheader])
        if at.selectbox:
            at.button[1].click().run(); assert at.success and inf.baca_log()[-1]["koreksi"]
    print("LULUS")
finally:
    if asli is None: os.remove(inf.LOG)
    else: open(inf.LOG, "wb").write(asli)
