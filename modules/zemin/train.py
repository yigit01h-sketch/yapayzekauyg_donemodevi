# -*- coding: utf-8 -*-
"""ZEMİN SIVILAŞMA — hocanın sağladığı şablon üzerinde tamamlanan eğitim dosyası.

Eğitim: python modules/zemin/train.py
Test:   python tools/test_modul.py zemin
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "lojistik": {"C": 1.0, "class_weight": None, "max_iter": 3000},
    "lojistik_dengeli": {"C": 1.0, "class_weight": "balanced", "max_iter": 3000},
    "rastgele_orman": {"n_estimators": 200, "max_depth": None,
                       "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05,
                          "max_depth": 2, "subsample": 1.0},
    "random_state": 0,
    "gecme_accuracy": 0.80, "gecme_recall": 0.65,
    "hedef_accuracy": 0.86, "hedef_recall": 0.80,
}
MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)
# Yalnızca altı sözleşme girdisi; sondaj_no, CSR, CRR, FS vb. yoktur.
on_isleme = ColumnTransformer([("sayi", StandardScaler(), X.columns.tolist())])
adaylar = {
    "Lojistik Regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(
        **PARAMETRELER["lojistik"], random_state=PARAMETRELER["random_state"]))]),
    "Dengeli Lojistik Regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(
        **PARAMETRELER["lojistik_dengeli"], random_state=PARAMETRELER["random_state"]))]),
    "Random Forest": Pipeline([("on", on_isleme), ("model", RandomForestClassifier(
        **PARAMETRELER["rastgele_orman"], random_state=PARAMETRELER["random_state"]))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingClassifier(
        **PARAMETRELER["gradient_boosting"], random_state=PARAMETRELER["random_state"]))]),
}
print("--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, aday in adaylar.items():
    print("---", ad, "---")
    sonuclar[ad] = cv_olc(MODUL, aday, X, y, gruplar)
# Önce hem accuracy hem recall hedefini aşanları seç.
ek_hedef = [ad for ad, s in sonuclar.items() if s["accuracy"] >= PARAMETRELER["hedef_accuracy"] and s["recall_pozitif"] >= PARAMETRELER["hedef_recall"]]
gecen = [ad for ad, s in sonuclar.items() if s["accuracy"] >= PARAMETRELER["gecme_accuracy"] and s["recall_pozitif"] >= PARAMETRELER["gecme_recall"]]
if ek_hedef:
    secilen = max(ek_hedef, key=lambda a: sonuclar[a]["accuracy"])
elif gecen:
    secilen = max(gecen, key=lambda a: sonuclar[a]["accuracy"])
else:
    secilen = max(sonuclar, key=lambda a: min(
        sonuclar[a]["accuracy"] / PARAMETRELER["gecme_accuracy"],
        sonuclar[a]["recall_pozitif"] / PARAMETRELER["gecme_recall"]))
print("Seçilen model:", secilen)
model = adaylar[secilen].fit(X, y)
anahtar = {"Lojistik Regresyon": "lojistik", "Dengeli Lojistik Regresyon": "lojistik_dengeli", "Random Forest": "rastgele_orman", "Gradient Boosting": "gradient_boosting"}
ayarlar = PARAMETRELER[anahtar[secilen]].copy()
ayarlar["random_state"] = PARAMETRELER["random_state"]
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen, parametreler={"on_isleme": "StandardScaler",
    "cv": "GroupKFold(5), gruplama=sondaj_no", **ayarlar},
    sinirlar=[
        "Model yapay sondaj verileriyle eğitilmiş olup gerçek geoteknik incelemenin yerine geçemez.",
        "Eğitimde bulunmayan zemin ve deprem koşullarında sıvılaşan tabakaları yakalama oranı düşebilir.",
        "SPT ve yeraltı su seviyesi ölçümlerindeki hatalar risk sınıflandırmasını etkileyebilir.",
    ])
