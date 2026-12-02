import random
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from ortak import KOK, DENEYLER, FINAL, bilgi, demo_listesi, tahmin_et, yuzde

adlar = bilgi()["sinif_adlari"]
liste = demo_listesi()

st.title("🔭 Canlı test")
st.caption("Bir galaksi seç: dört model aynı fotoğrafı aynı anda sınıflandırsın.")

kaynak = st.radio("Fotoğraf kaynağı", ["Test setinden seç", "Fotoğraf yükle"],
                  horizontal=True, label_visibility="collapsed")

foto, gercek = None, None
if kaynak == "Test setinden seç":
    a, b = st.columns([3, 1])
    filtre = a.selectbox("Sınıf", ["Tüm sınıflar"] + adlar, label_visibility="collapsed")
    adaylar = liste if filtre == "Tüm sınıflar" else [d for d in liste if adlar[d["sinif"]] == filtre]
    if b.button("🎲 Yeni galaksi", width="stretch") or st.session_state.get("demo") not in adaylar:
        st.session_state.demo = random.choice(adaylar)
    secilen = st.session_state.demo
    foto = Image.open(KOK / "demo" / secilen["dosya"])
    gercek = secilen["sinif"]
else:
    yuklenen = st.file_uploader("Galaksi fotoğrafı yükle", type=["png", "jpg", "jpeg"])
    st.caption("Modeller yalnızca galaksi fotoğraflarıyla eğitildi. Başka fotoğraflarda anlamsız tahmin yapar.")
    if yuklenen:
        foto = Image.open(yuklenen)

if foto is None:
    st.stop()

olasiliklar = tahmin_et(foto)
sirali = [FINAL] + [k for k in DENEYLER if k != FINAL]
tahminler = {}

sol, sag = st.columns([1, 2])
sol.image(foto, width="stretch")
if gercek is not None:
    sol.markdown(f"**Doğru cevap:** {adlar[gercek]}")

with sag:
    kutular = st.columns(2) + st.columns(2)
    for kutu, kod in zip(kutular, sirali):
        p = olasiliklar[kod]
        ilk, ikinci = np.argsort(p)[::-1][:2]
        tahminler[kod] = int(ilk)
        with kutu.container(border=True):
            st.markdown(f"**{'★ ' if kod == FINAL else ''}{DENEYLER[kod]['ad']}**")
            isaret = "" if gercek is None else ("✅ " if ilk == gercek else "❌ ")
            st.markdown(f"#### {isaret}{adlar[ilk]}")
            st.progress(float(p[ilk]), text=f"Güven: {yuzde(p[ilk])}")
            st.caption(f"2. tahmin: {adlar[ikinci]} ({yuzde(p[ikinci])})")

en_cok, adet = Counter(tahminler.values()).most_common(1)[0]
ekler = {2: "2'si", 3: "3'ü", 4: "4'ü"}
ozet = (f"4 modelden {ekler[adet]} aynı tahminde: **{adlar[en_cok]}**." if adet > 1
        else "4 model de farklı tahminde bulundu.")
if gercek is not None:
    dogru = sum(t == gercek for t in tahminler.values())
    ozet += f" {dogru}/4 model doğru bildi."
st.info(ozet)

with st.expander("10 sınıfın olasılıkları"):
    df = pd.DataFrame([{"Model": kod, "Sınıf": adlar[i], "Olasılık (%)": olasiliklar[kod][i] * 100}
                       for kod in sirali for i in range(10)])
    fig = px.bar(df, x="Olasılık (%)", y="Sınıf", color="Model", orientation="h", barmode="group",
                 color_discrete_map={"D1": "#e07b54", "D2": "#5b9bd5", "D3": "#7fbf7f", "D4": "#b39ddb"})
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), legend_title=None,
                      yaxis={"categoryorder": "array", "categoryarray": adlar[::-1]})
    st.plotly_chart(fig, width="stretch")