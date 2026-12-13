import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from .on_isleme import hazirla
from .veri_hazirlama import OZELLIKLER


def model_adaylari():
    return {
        "Ridge": [(f"alpha={a}", Ridge(alpha=a)) for a in (0.1, 1, 10, 100)],
        "Random Forest": [
            (
                f"{n} ağaç / yaprak {y}",
                RandomForestRegressor(
                    n_estimators=n, min_samples_leaf=y, random_state=42, n_jobs=2
                )
            ) for n in (80, 200) for y in (6, 12)
        ],
        "ANN": [
            (
                " + ".join(map(str, katman)),
                TransformedTargetRegressor(
                    regressor=MLPRegressor(
                        hidden_layer_sizes=katman, max_iter=500, random_state=42
                    ),
                    transformer=RobustScaler()
                )
            ) for katman in ((8,), (16,), (32,), (16, 8))
        ]
    }


def modelleri_sec(egitim_maclari, yil):
    egitim_ozellikleri = egitim_maclari[OZELLIKLER]
    egitim_farklari = egitim_maclari.skor_farki
    gunler = egitim_maclari.date.value_counts().sort_index().cumsum().iloc[:-1]
    kesim = (gunler / len(egitim_maclari) - .8).abs().idxmin()
    ic_egitim = egitim_maclari.date <= kesim
    assert egitim_maclari.date[ic_egitim].max() < egitim_maclari.date[~ic_egitim].min()
    veri = hazirla(egitim_ozellikleri[ic_egitim], egitim_ozellikleri[~ic_egitim])
    modeller = {}
    secimler = []
    for ad, adaylar in model_adaylari().items():
        kayitlar = []
        for ayar, aday in adaylar:
            aday.fit(veri.egitim, egitim_farklari[ic_egitim])
            hata = mean_absolute_error(egitim_farklari[~ic_egitim], aday.predict(veri.sinama))
            kayitlar.append(
                dict(
                    sezon=yil,
                    model=ad,
                    ayar=ayar,
                    MAE=hata,
                    son_ic_egitim_gunu=kesim,
                    dogrulama_mac=int((~ic_egitim).sum()),
                    secildi=False
                )
            )
        en_iyi = int(np.argmin([satir["MAE"] for satir in kayitlar]))
        kayitlar[en_iyi]["secildi"] = True
        modeller[ad] = adaylar[en_iyi][1]
        secimler.extend(kayitlar)

    return modeller, secimler


def modelleri_egit(modeller, egitim, farklar):
    for model in modeller.values():
        model.fit(egitim, farklar)
