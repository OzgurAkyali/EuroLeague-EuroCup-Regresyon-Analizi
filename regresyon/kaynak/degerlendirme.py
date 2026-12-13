import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .veri_hazirlama import OZELLIKLER


def mac_tahminleri(modeller, veri, egitim_farklari, sinama_maclari):
    form = veri.sinama_dolu
    tahminler = {"Eğitim ortalaması": np.full(len(sinama_maclari), egitim_farklari.mean())}
    beklenen_a = (form.a_atilan + form.b_yenen) / 2
    beklenen_b = (form.b_atilan + form.a_yenen) / 2
    tahminler["Form ortalaması"] = beklenen_a - beklenen_b
    tahmin_tablosu = sinama_maclari[[
        "game_id", "date", "turnuva", "season_code", "team_a", "team_b", "score_a", "score_b",
        "skor_farki"
    ]].copy()

    for ad, model in modeller.items():
        tahminler[ad] = model.predict(veri.sinama)
    for ad, tahmin in tahminler.items():
        tahmin_tablosu[ad] = tahmin
    return tahmin_tablosu


def ortak_etki(model, islenmis_egitim, islenmis_sinama, yil):
    koseler = {}
    for a in (.25, .75):
        for b in (.25, .75):
            senaryo = islenmis_sinama.copy()
            for ozellik, yuzdelik in [("a_atilan", a), ("b_yenen", b)]:
                no = OZELLIKLER.index(ozellik)
                senaryo[:, no] = np.quantile(islenmis_egitim[:, no], yuzdelik)
            koseler[a, b] = model.predict(senaryo).mean()
    return dict(
        sezon=yil,
        mac=len(islenmis_sinama),
        dusuk_dusuk=koseler[.25, .25],
        yuksek_dusuk=koseler[.75, .25],
        dusuk_yuksek=koseler[.25, .75],
        yuksek_yuksek=koseler[.75, .75]
    )


def modelleri_karsilastir(tahmin_tablosu, modeller):
    metrik_kayitlari = []
    for model_adi in ["Eğitim ortalaması", "Form ortalaması", *modeller]:
        for turnuva_grubu, alt_tablo in [("Genel", tahmin_tablosu), *tahmin_tablosu.groupby("turnuva")]:
            gercek_fark, tahmini_fark = alt_tablo.skor_farki, alt_tablo[model_adi]
            belirleme_katsayisi = r2_score(gercek_fark, tahmini_fark)
            mac_sayisi = len(alt_tablo)
            ozellik_sayisi = len(OZELLIKLER)
            galip_var = gercek_fark.ne(0)
            yuzde_hata = ((gercek_fark[galip_var] - tahmini_fark[galip_var]) /
                          gercek_fark[galip_var]).abs()
            metrik_kayitlari.append(
                {
                    "turnuva": turnuva_grubu,
                    "mac": mac_sayisi,
                    "model": model_adi,
                    "MAE": mean_absolute_error(gercek_fark, tahmini_fark),
                    "RMSE": np.sqrt(mean_squared_error(gercek_fark, tahmini_fark)),
                    "galipli_mac": int(galip_var.sum()),
                    "galip_dogrulugu": (
                        np.sign(gercek_fark[galip_var]) == np.sign(tahmini_fark[galip_var])
                    ).mean(),
                    "MAPE_sifir_haric_yuzde": yuzde_hata.mean() * 100,
                    "R2": belirleme_katsayisi,
                    "duzeltilmis_R2": (
                        1 - (1 - belirleme_katsayisi) * (mac_sayisi - 1) / (mac_sayisi - ozellik_sayisi - 1)
                        if model_adi in modeller else np.nan
                    )
                }
            )
    return pd.DataFrame(metrik_kayitlari).sort_values(["turnuva", "MAE"])
