import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

KOK = Path(__file__).parent

DENEYLER = {
    "D1": {"klasor": "D1_densenet_temel", "mimari": "densenet121",
           "ad": "D1 · DenseNet121 · önişleme yok"},
    "D2": {"klasor": "D2_densenet_tam", "mimari": "densenet121",
           "ad": "D2 · DenseNet121 · önişleme var (FİNAL)"},
    "D3": {"klasor": "D3_resnet50_tam", "mimari": "resnet50",
           "ad": "D3 · ResNet50 · önişleme var"},
    "D4": {"klasor": "D4_densenet_lr1e5", "mimari": "densenet121",
           "ad": "D4 · DenseNet121 · öğrenme oranı 1e-5"},
}
FINAL = "D2"

SINIF_ACIKLAMALARI = [
    "Şekli düzensiz, bozulmuş galaksiler. Genellikle başka bir galaksiyle etkileşimin izlerini taşır.",
    "İki ya da daha fazla galaksinin çarpışıp birleşmekte olduğu sistemler.",
    "Neredeyse tam yuvarlak, kolları olmayan, pürüzsüz görünümlü (eliptik) galaksiler.",
    "Hafif basık, oval görünen pürüzsüz galaksiler.",
    "Çok uzun ve ince, puroya benzeyen pürüzsüz galaksiler.",
    "Merkezinde çubuk şeklinde parlak bir yapı olan ve kollarını bu çubuğun uçlarından açan sarmallar.",
    "Merkez çubuğu olmayan, kolları merkeze sıkıca sarılmış sarmal galaksiler.",
    "Merkez çubuğu olmayan, kolları geniş açıyla ve gevşekçe açılan sarmal galaksiler.",
    "Diskini yandan gördüğümüz, ortasında şişkinlik olmayan ince galaksiler.",
    "Yandan görülen ve ortasında belirgin bir şişkinlik bulunan galaksiler.",
]


def yuzde(x, basamak=1):
    return f"%{x * 100:.{basamak}f}".replace(".", ",")


def ondalik(x, basamak=3):
    return f"{x:.{basamak}f}".replace(".", ",")


def binlik(n):
    return f"{int(n):,}".replace(",", ".")


@st.cache_data
def bilgi():
    return json.loads((KOK / "proje_bilgisi.json").read_text(encoding="utf-8"))


@st.cache_data
def rapor(kod, set_adi):
    yol = KOK / "sonuclar" / DENEYLER[kod]["klasor"] / f"{set_adi}_rapor.json"
    return json.loads(yol.read_text(encoding="utf-8"))


@st.cache_data
def gecmis(kod):
    yol = KOK / "sonuclar" / DENEYLER[kod]["klasor"] / "gecmis.json"
    return pd.DataFrame(json.loads(yol.read_text(encoding="utf-8")))


@st.cache_data
def demo_listesi():
    return json.loads((KOK / "demo" / "etiketler.json").read_text(encoding="utf-8"))


ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
YAYILIM = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_kur(mimari):
    if mimari == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.classifier.in_features, 10))
    else:
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, 10))
    return m


@st.cache_resource(show_spinner="Modeller yükleniyor (ilk açılışta birkaç saniye sürer)...")
def modelleri_yukle():
    sozluk = {}
    for kod, d in DENEYLER.items():
        m = model_kur(d["mimari"])
        agirliklar = torch.load(KOK / "modeller" / f"{kod}.pt", map_location="cpu", weights_only=True)
        m.load_state_dict(agirliklar)
        sozluk[kod] = m.eval()
    return sozluk


def hazirla(foto):
    foto = foto.convert("RGB")
    k = min(foto.size)
    sol, ust = (foto.width - k) // 2, (foto.height - k) // 2
    foto = foto.crop((sol, ust, sol + k, ust + k)).resize((224, 224), Image.BICUBIC)
    dizi = (np.asarray(foto, dtype=np.float32) / 255.0 - ORTALAMA) / YAYILIM
    return torch.from_numpy(dizi.transpose(2, 0, 1)).unsqueeze(0)


@torch.no_grad()
def tahmin_et(foto):
    girdi = hazirla(foto)
    return {kod: torch.softmax(m(girdi), dim=1)[0].numpy()
            for kod, m in modelleri_yukle().items()}