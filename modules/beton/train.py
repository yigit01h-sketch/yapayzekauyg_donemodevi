# -*- coding: utf-8 -*-
"""BETON DAYANIMI — hocanın sağladığı şablon üzerinde tamamlanan eğitim dosyası.

Eğitim: python modules/beton/train.py
Test:   python tools/test_modul.py beton
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# Beton: yalnızca izin verilen sekiz girdi kullanılır; su_bag_orani ve numune_no girdi değildir.
PARAMETRELER = {
    "ridge_alpha": 2.0,
    "rastgele_orman": {"n_estimators": 250, "max_depth": None,
                       "min_samples_leaf": 1, "max_features": 1.0},
    "gradient_boosting": {"n_estimators": 400, "learning_rate": 0.06,
                          "max_depth": 2, "subsample": 0.85, "min_samples_leaf": 2},
    "extra_trees": {"n_estimators": 250, "min_samples_leaf": 1,
                    "max_features": 1.0},
    "hist_gradient_boosting": {"max_iter": 400, "learning_rate": 0.06,
                               "max_leaf_nodes": 15, "l2_regularization": 0.0},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 0.01,
            "learning_rate_init": 0.001, "max_iter": 1300,
            "early_stopping": True},
    "random_state": 0,
    "mlp_aktif": True,
}
MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)
on_isleme = ColumnTransformer([("sayi", StandardScaler(), X.columns.tolist())])
adaylar = {
    "Ridge": Pipeline([("on", on_isleme), ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"]))]),
    "Random Forest": Pipeline([("on", on_isleme), ("model", RandomForestRegressor(
        **PARAMETRELER["rastgele_orman"], random_state=PARAMETRELER["random_state"]))]),
    "Gradient Boosting": Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(
        **PARAMETRELER["gradient_boosting"], random_state=PARAMETRELER["random_state"]))]),
    "Extra Trees": Pipeline([("on", on_isleme), ("model", ExtraTreesRegressor(
        **PARAMETRELER["extra_trees"], random_state=PARAMETRELER["random_state"]))]),
    "HistGradientBoosting": Pipeline([("on", on_isleme), ("model", HistGradientBoostingRegressor(
        **PARAMETRELER["hist_gradient_boosting"], random_state=PARAMETRELER["random_state"]))]),
}
if PARAMETRELER["mlp_aktif"]:
    # Hocanın özel talimatı: MLP için Y hedefi standartlaştırılır; log dönüşüm YOK.
    adaylar["MLP + standart hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", MLPRegressor(
            **PARAMETRELER["mlp"], random_state=PARAMETRELER["random_state"]))]),
        transformer=StandardScaler())

print("--- Taban model ---")
taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = {}
for ad, aday in adaylar.items():
    print("---", ad, "---")
    sonuclar[ad] = cv_olc(MODUL, aday, X, y, gruplar)
secilen = max(sonuclar, key=lambda ad: sonuclar[ad]["r2"])
print("Seçilen model:", secilen)
model = adaylar[secilen].fit(X, y)
anahtar = {"Random Forest": "rastgele_orman", "Gradient Boosting": "gradient_boosting", "Extra Trees": "extra_trees", "HistGradientBoosting": "hist_gradient_boosting", "MLP + standart hedef": "mlp"}
if secilen == "Ridge":
    ayarlar = {"alpha": PARAMETRELER["ridge_alpha"]}
else:
    ayarlar = PARAMETRELER[anahtar[secilen]].copy()
    ayarlar["random_state"] = PARAMETRELER["random_state"]
model_kaydet(MODUL, model, X, y, cv=sonuclar[secilen], taban=taban,
    algoritma=secilen,
    parametreler={"on_isleme": "StandardScaler",
                 "hedef_donusumu": "standart" if "MLP" in secilen else "yok",
                 "cv": "KFold(5, shuffle=True, random_state=42)", **ayarlar},
    sinirlar=[
        "Model, 400 yapay beton karışımıyla eğitildiğinden gerçek şantiyede dayanım kontrolünün yerine geçmez.",
        "Eğitim aralığı dışındaki karışımlarda, farklı çimento çeşitlerinde ve kür koşullarında tahmin hatası artabilir.",
        "Çevre sıcaklığı, kür yöntemi ve malzeme özellikleri veri setinde bulunmadığından tahmin her durumu açıklayamaz.",
    ])
