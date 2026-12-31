"""Aplikasi online: streamlit run app.py"""
import json
import streamlit as st
import inference as inf

JAWAB = {"tanya_jadwal": "Silakan cek jadwal di portal akademik atau pengumuman fakultas.",
         "tanya_nilai": "Silakan cek nilai di SIAKAD atau hubungi dosen pengampu.",
         "tanya_krs": "Untuk urusan KRS, hubungi dosen wali atau bagian akademik.",
         "tanya_beasiswa": "Info beasiswa dapat ditanyakan ke bagian kemahasiswaan.",
         "tanya_dosen": "Info dosen dapat ditanyakan ke program studi.",
         "tanya_administrasi": "Silakan hubungi bagian administrasi fakultas.",
         "lainnya": "Pertanyaan umum, silakan hubungi layanan informasi fakultas."}
load = st.cache_resource(inf.muat)
versi, model = load(inf.versi_terbaru())
st.title("Klasifikasi Intent Pertanyaan Mahasiswa FAST")
st.caption(f"Model {versi}. Jangan menulis data pribadi.")
teks = st.text_input("Tulis pertanyaan Anda")
if st.button("Kirim"):
    st.session_state.pop("hasil", None)
    galat = inf.validasi(teks)
    if galat:
        st.warning(galat)
    else:
        label, yakin, ms = inf.prediksi(model, teks)
        st.session_state.hasil = (inf.catat(versi, teks, label, yakin, ms), label, yakin, ms)
if "hasil" in st.session_state:
    i, label, yakin, ms = st.session_state.hasil
    st.subheader(f"Intent: {label}")
    st.write(JAWAB.get(label, "Maaf, pertanyaan belum dikenali."))
    st.caption(f"Keyakinan {yakin:.0%} · waktu respons {ms:.1f} ms")
    if yakin < 0.5:
        st.info("Model kurang yakin. Mohon bantu koreksi bila salah.")
    benar = st.selectbox("Intent yang benar (umpan balik)", json.load(open("models/label_map.json")))
    if st.button("Simpan umpan balik"):
        inf.koreksi(i, benar); st.success("Umpan balik tersimpan.")
