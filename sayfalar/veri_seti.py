import pandas as pd
import plotly.express as px
import streamlit as st
from ortak import KOK, SINIF_ACIKLAMALARI, bilgi, rapor, demo_listesi, binlik

B = bilgi()
adlar, toplam, egitim = B["sinif_adlari"], B["toplam_sayilar"], B["egitim_sayilari"]
test = [int(rapor("D2", "test")["rapor"][a]["support"]) for a in adlar]
dogr = [t - e - s for t, e, s in zip(toplam, egitim, test)]

st.title("🗂️ Veri seti: Galaxy10 DECaLS")
st.caption("Gökyüzü taraması fotoğrafları · etiketler Galaxy Zoo gönüllülerinden")

c1, c2, c3 = st.columns(3)
c1.metric("Görüntü", binlik(sum(toplam)))
c2.metric("Sınıf", len(adlar))
c3.metric("En büyük / en küçük sınıf", f"{max(toplam) / min(toplam):.1f} kat".replace(".", ","))

df = pd.DataFrame({"Sınıf": adlar, "Görüntü": toplam, "Açıklama": SINIF_ACIKLAMALARI})
fig = px.bar(df.sort_values("Görüntü"), x="Görüntü", y="Sınıf", orientation="h",
             text="Görüntü", hover_data={"Açıklama": True})
fig.update_traces(marker_color="#5b9bd5", textposition="outside")
fig.update_layout(height=380, margin=dict(l=10, r=40, t=10, b=10), yaxis_title=None, xaxis_title=None)
st.plotly_chart(fig, width="stretch")

secim = st.selectbox("Örnek görmek için bir sınıf seç", range(10),
                     format_func=lambda i: adlar[i])
ornekler = [d for d in demo_listesi() if d["sinif"] == secim]
for sutun, d in zip(st.columns(len(ornekler)), ornekler):
    sutun.image(str(KOK / "demo" / d["dosya"]), width="stretch")

with st.expander("Eğitim / doğrulama / test ayrımı (%80 / %10 / %10)"):
    ayrim = pd.DataFrame({"Sınıf": adlar, "Eğitim": egitim, "Doğrulama": dogr, "Test": test})
    st.dataframe(ayrim, hide_index=True, width="stretch")
    st.caption("Her sınıftan aynı oranda ayrıldı. Sabit tohum: 42. Test seti en sona saklandı.")