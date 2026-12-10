# -*- coding: utf-8 -*-
"""BİNA HASAR — hocanın sağladığı şablon üzerinde tamamlanan eğitim dosyası.

Eğitim: python modules/hasar/train.py
Test:   python tools/test_modul.py hasar
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

PARAMETRELER = {
    "lojistik": {"C": 1.0, "class_weight": None, "max_iter": 3000},
    "rastgele_orman": {"n_estimators": 200, "max_depth": None,
                       "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": None},
    "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.05,
                          "max_depth": 2, "subsample": 1.0},
    "random_state": 0,
}
MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)
kategorik = X.select_dtypes(exclude="number").columns.tolist()
sayisal = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategorik),
    ("sayi", StandardScaler(), sayisal),
])
adaylar = {
    "Lojistik Regresyon": Pipeline([("on", on_isleme), ("model", LogisticRegression(
        **PARAMETRELER["lojistik"], random_state=PARAMETRELER["random_state"]))]),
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
secilen = max(sonuclar, key=lambda ad: sonuclar[ad]["accuracy"])
print("Seçilen model:", secilen)
model = adaylar[secilen].fit(X, y)
anahtar = {"Lojistik Regresyon": "lojistik", "Random Forest": "rastgele_orman", "Gradient Boosting": "gradient_boosting"}
ayarlar = PARAMETRELER[anahtar[secilen]].copy()
ayarlar["random_state"] = PARAMETRELER["random_state"]
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen, parametreler={"on_isleme": "OneHotEncoder + StandardScaler",
    "cv": "StratifiedKFold(5, shuffle=True, random_state=42)", **ayarlar},
    sinirlar=[
        "Model yapay hasar verileriyle eğitilmiş olup gerçek bir deprem sonrası uzman incelemesinin yerini tutamaz.",
        "Eğitimde az temsil edilen yapı türleri ve deprem koşullarında hasar seviyesi hatalı sınıflandırılabilir.",
        "Çatlak ve deformasyon ölçüm hataları yanlış sınıflandırmaya neden olabilir.",
    ])
