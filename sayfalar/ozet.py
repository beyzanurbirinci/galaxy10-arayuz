import streamlit as st
from ortak import DENEYLER, FINAL, bilgi, rapor, yuzde, ondalik, binlik

B = bilgi()
test_final = rapor(FINAL, "test")["rapor"]
test_d1 = rapor("D1", "test")["rapor"]
katki = (test_final["accuracy"] - test_d1["accuracy"]) * 100

st.title("🌌 Galaksi Şekli Sınıflandırma")
st.markdown("Galaksi fotoğraflarını şekillerine göre **10 sınıfa** ayıran CNN modelleri: "
            "transfer öğrenme ile eğitilip dört deneyle karşılaştırıldı.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test başarısı", yuzde(test_final["accuracy"]))
c2.metric("Test makro F1", ondalik(test_final["macro avg"]["f1-score"]))
c3.metric("Önişlemenin katkısı", f"+{katki:.1f} puan".replace(".", ","))
c4.metric("Görüntü", binlik(sum(B["toplam_sayilar"])))

st.success(f"**Final model:** {DENEYLER[FINAL]['ad']}")