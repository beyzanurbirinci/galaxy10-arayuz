import streamlit as st

st.set_page_config(page_title="Galaxy10 – Galaksi Sınıflandırma", page_icon="🌌", layout="wide")

sayfalar = [
    st.Page("sayfalar/ozet.py", title="Özet", icon="🏠", default=True),
    st.Page("sayfalar/veri_seti.py", title="Veri seti", icon="🗂️"),
    st.Page("sayfalar/surec_sonuclar.py", title="Süreç ve sonuçlar", icon="📊"),
    st.Page("sayfalar/canli_test.py", title="Canlı test", icon="🔭"),
]
st.navigation(sayfalar).run()