import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from ortak import KOK, DENEYLER, FINAL, bilgi, rapor, gecmis, demo_listesi, yuzde, ondalik

B = bilgi()
adlar = B["sinif_adlari"]
agirlik = B["sinif_agirliklari"]
t_final = rapor(FINAL, "test")["rapor"]

st.title("📊 Süreç ve sonuçlar")

st.subheader("1 · Önişleme")
c1, c2, c3, c4 = st.columns(4)
c1.markdown("**Ayırma**  \n%80 eğitim · %10 doğrulama · %10 test")
c2.markdown("**Boyut**  \n256×256 → 224×224")
c3.markdown("**Veri çoğaltma**  \n90° döndürme + aynalama")
c4.markdown(f"**Sınıf ağırlıkları**  \nPuro ×{agirlik[4]:.1f} · Yuvarlak düz ×{agirlik[2]:.2f}".replace(".", ","))

ornek = next(d for d in demo_listesi() if d["sinif"] == 5)
foto = np.asarray(Image.open(KOK / "demo" / ornek["dosya"]).convert("RGB"))
gorunumler = [np.rot90(foto, k) for k in range(4)] + [np.rot90(foto[:, ::-1], k) for k in range(4)]
for sutun, g in zip(st.columns(8), gorunumler):
    sutun.image(np.ascontiguousarray(g), width="stretch")
st.caption("Aynı galaksinin 8 görünümü. Uzayda “yukarı” yok: model yönü değil şekli öğreniyor.")

st.subheader("2 · Dört deney")
ozellikler = {"D1": ("DenseNet121", "Yok", "1e-4"), "D2": ("DenseNet121", "Var", "1e-4"),
              "D3": ("ResNet50", "Var", "1e-4"), "D4": ("DenseNet121", "Var", "1e-5")}
satirlar = []
for kod, (model, onisleme, lr) in ozellikler.items():
    d = rapor(kod, "dogrulama")["rapor"]
    t = rapor(kod, "test")["rapor"]
    satirlar.append({"Deney": kod + (" ★" if kod == FINAL else ""), "Model": model,
                     "Önişleme": onisleme, "Öğrenme oranı": lr,
                     "Doğrulama başarısı": yuzde(d["accuracy"]), "Test başarısı": yuzde(t["accuracy"]),
                     "Test makro F1": ondalik(t["macro avg"]["f1-score"])})
st.dataframe(pd.DataFrame(satirlar), hide_index=True, width="stretch")
st.caption("★ Final model. Test setine bakılmadan, yalnızca doğrulama sonuçlarına göre seçildi.")

st.subheader("3 · Önişleme ezberi azalttı")
parcalar = []
for kod in ["D1", "D2"]:
    g = gecmis(kod)
    for sutun, set_adi in [("egitim_basari", "eğitim"), ("dogr_basari", "doğrulama")]:
        parcalar.append(pd.DataFrame({"Tur": g["tur"], "Başarı (%)": g[sutun] * 100,
                                      "Deney": kod, "Set": set_adi}))
fig = px.line(pd.concat(parcalar), x="Tur", y="Başarı (%)", color="Deney", line_dash="Set",
              color_discrete_map={"D1": "#e07b54", "D2": "#5b9bd5"},
              line_dash_map={"eğitim": "dot", "doğrulama": "solid"})
fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend_title=None, yaxis_range=[25, 100])
st.plotly_chart(fig, width="stretch")
g1 = gecmis("D1")
st.caption(f"Noktalı çizgi eğitim, düz çizgi doğrulama. D1'de (önişleme yok) eğitim "
           f"{yuzde(g1['egitim_basari'].iloc[-1])} olurken doğrulama {yuzde(g1['dogr_basari'].iloc[-1])}'te kaldı: "
           "model ezberledi. D2'de iki çizgi birbirine çok daha yakın.")

st.subheader("4 · Final model test setinde")
sol, sag = st.columns([3, 2])
cm = np.array(rapor(FINAL, "test")["karisiklik"])
oran = cm / cm.sum(axis=1, keepdims=True) * 100
fig2 = px.imshow(oran.round(0), x=adlar, y=adlar, text_auto=".0f", zmin=0, zmax=100,
                 color_continuous_scale=[[0, "#1b2230"], [1, "#5b9bd5"]],
                 labels=dict(x="Modelin tahmini", y="Gerçek sınıf", color="%"))
fig2.update_traces(textfont_color="white")
fig2.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
sol.plotly_chart(fig2, width="stretch")

f1 = {a: t_final[a]["f1-score"] for a in adlar}
karisma = oran.copy()
np.fill_diagonal(karisma, 0)
i, j = np.unravel_index(karisma.argmax(), karisma.shape)
sag.metric("Test başarısı", yuzde(t_final["accuracy"]))
sag.metric("Test makro F1", ondalik(t_final["macro avg"]["f1-score"]))
sag.markdown(
    f"- **En kolay sınıf:** {max(f1, key=f1.get)} (F1 {ondalik(max(f1.values()), 2)})\n"
    f"- **En zor sınıf:** {min(f1, key=f1.get)} (F1 {ondalik(min(f1.values()), 2)})\n"
    f"- **En çok karışan:** {adlar[i]} → {adlar[j]} (%{oran[i, j]:.0f})\n"
    f"- **Puro:** yakalama {yuzde(t_final[adlar[4]]['recall'])}"
)

with st.expander("Ayrıntılar: sınıf bazında F1 ve makalelerle karşılaştırma"):
    f1_tablo = pd.DataFrame({kod: [rapor(kod, "test")["rapor"][a]["f1-score"] for a in adlar]
                             for kod in DENEYLER}, index=adlar).round(3)
    st.dataframe(f1_tablo, width="stretch")
    st.markdown(
        "| Çalışma | Model | Başarı |\n|---|---|---|\n"
        "| Chen (2023) | VGG16 | %81 |\n"
        "| Lei Yi (2025) | ResNet50 | %81 |\n"
        f"| **Bu proje** | **DenseNet121** | **{yuzde(t_final['accuracy'])}** |\n"
        "| Le ve ark. (2025) | EfficientNetB5 | %87 |\n"
        "| DenseNet çalışması (2022) | DenseNet121 | ~%89 |\n"
        "| 2026 çalışması | ResNet101 | %89,4 |"
    )
    st.caption("Makaleler veriyi farklı oranlarda ayırdığı için karşılaştırma birebir değildir.")