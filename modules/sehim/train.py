# -*- coding: utf-8 -*-
"""KİRİŞ SEHİM — hocanın sağladığı şablon üzerinde tamamlanan eğitim dosyası.

Eğitim: python modules/sehim/train.py
Test:   python tools/test_modul.py sehim
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# Serbest ayarlar burada toplanmıştır.
PARAMETRELER = {
    "ridge_alpha": 2.0,
    "rastgele_orman": {"n_estimators": 200, "max_depth": None,
                       "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 400, "learning_rate": 0.05,
                          "max_depth": 2, "subsample": 0.85,
                          "min_samples_leaf": 2},
    "ridge_log_hedef": True,
    "random_state": 0,
}

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)

# Sadece hocanın verdiği sözleşme sütunları; X, veri_yukle tarafından seçilir.
kategorik = X.select_dtypes(exclude="number").columns.tolist()
sayisal = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategorik),
    ("sayi", StandardScaler(), sayisal),
])

adaylar = {
    "Lineer": Pipeline([("on", on_isleme), ("model", LinearRegression())]),
    "Ridge": Pipeline([("on", on_isleme), ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"]))]),
    "Rastgele orman": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=PARAMETRELER["random_state"]))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=PARAMETRELER["random_state"]))]),
}
if PARAMETRELER["ridge_log_hedef"]:
    adaylar["Ridge + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"]))]),
        func=np.log, inverse_func=np.exp)

print("--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, aday in adaylar.items():
    print("---", ad, "---")
    sonuclar[ad] = cv_olc(MODUL, aday, X, y, gruplar)

secilen = max(sonuclar, key=lambda ad: sonuclar[ad]["r2"])
print("Seçilen model:", secilen)
model = adaylar[secilen].fit(X, y)

if secilen == "Rastgele orman":
    ayarlar = PARAMETRELER["rastgele_orman"].copy()
elif secilen == "Gradient Boosting":
    ayarlar = PARAMETRELER["gradient_boosting"].copy()
elif "Ridge" in secilen:
    ayarlar = {"alpha": PARAMETRELER["ridge_alpha"]}
else:
    ayarlar = {}
if secilen in ("Rastgele orman", "Gradient Boosting"):
    ayarlar["random_state"] = PARAMETRELER["random_state"]

model_kaydet(
    MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "OneHotEncoder + StandardScaler",
        "hedef_donusumu": "log" if "log" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **ayarlar,
    },
    sinirlar=['Model yapay kiriş verileriyle eğitilmiş olup gerçek elemanlarda yapılacak mühendislik hesabının yerini tutmaz.', 'Alışılmadık mesnet koşulları, farklı kesit tipleri ve eğitim aralığı dışındaki yüklerde tahminler sapabilir.', 'Çatlama, sünme ve uzun süreli malzeme davranışı gibi tüm etkiler girdi olarak temsil edilmemiştir.'],
)
# -*- coding: utf-8 -*-
"""
SEHIM MODÜLÜ — SİZİN İŞİNİZ.

Önce TALIMAT.md dosyasını okuyun (bu dosyayı bir yapay zekâ asistanına verebilirsiniz).
Enerji modülünün modules/enerji/train.py dosyası tam bir örnektir; aynı iskeleti kullanın.

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretmesi gereken dosyalar:        modules/sehim/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sehim
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)

# TODO 1: sklearn Pipeline kurun (ön işleme + model).
# TODO 2: taban_olc ve cv_olc ile en az iki adayı karşılaştırın.
# TODO 3: en iyisini TÜM veriyle fit edin ve model_kaydet(...) ile kaydedin.
raise NotImplementedError("Bu modül henüz yazılmadı. TALIMAT.md dosyasını okuyun.")
