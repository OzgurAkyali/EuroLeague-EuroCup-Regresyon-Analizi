import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .veri_hazirlama import OZELLIKLER


def permutasyon_onemi(modeller, sinama, farklar):
    onemler = {}
    for ad, model in modeller.items():
        onemler[ad] = permutation_importance(
            model,
            sinama,
            farklar,
            scoring="neg_mean_absolute_error",
            n_repeats=10,
            random_state=42
        ).importances_mean
    return pd.DataFrame(onemler, index=OZELLIKLER)


def ridge_shap(ridge_modeli, islenmis_egitim, islenmis_sinama, tahmin):
    shap_katkilari = (islenmis_sinama - islenmis_egitim.mean(axis=0)) * ridge_modeli.coef_
    temel_tahmin = ridge_modeli.predict(islenmis_egitim.mean(axis=0, keepdims=True))[0]
    np.testing.assert_allclose(temel_tahmin + shap_katkilari.sum(axis=1), tahmin)

    return shap_katkilari


def gercek_tahmin_grafigi(tahmin_tablosu, sonuc_klasoru):
    sekil, eksen = plt.subplots(figsize=(8, 4))
    for turnuva, grup in tahmin_tablosu.groupby("turnuva"):
        eksen.scatter(grup.skor_farki, grup.Ridge, s=10, alpha=.45, label=turnuva)
    sinir = tahmin_tablosu[["skor_farki", "Ridge"]].abs().max().max()
    eksen.plot([-sinir, sinir], [-sinir, sinir], "--", color="grey")
    eksen.set(xlabel="Gerçek skor farkı (sayı)", ylabel="Ridge tahmini (sayı)")
    eksen.legend()
    sekil.tight_layout()
    sekil.savefig(sonuc_klasoru / "gercek_tahmin.png", dpi=150)
    plt.close(sekil)


def permutasyon_grafigi(onem_tablosu, sonuc_klasoru):
    modeller = list(onem_tablosu.columns)
    onem_tablosu.to_csv(sonuc_klasoru / "permutasyon_onemi.csv")
    sekil, eksenler = plt.subplots(1, len(modeller), figsize=(12, 4), sharex=True)
    siralama_kayitlari = []
    for eksen, model_adi in zip(eksenler, modeller):
        sirali_onemler = onem_tablosu[model_adi].sort_values(ascending=False)
        siralama_kayitlari.extend(
            {
                "model": model_adi,
                "sira": sira,
                "ozellik": ozellik,
                "MAE_artisi": deger
            } for sira, (ozellik, deger) in enumerate(sirali_onemler.items(), start=1)
        )
        sirali_onemler.plot.barh(ax=eksen, title=model_adi)
        eksen.invert_yaxis()
    pd.DataFrame(siralama_kayitlari).to_csv(
        sonuc_klasoru / "permutasyon_onemi_siralama.csv", index=False
    )
    sekil.supxlabel("Özellik karıştırılınca MAE artışı (sayı)")
    sekil.tight_layout()
    sekil.savefig(sonuc_klasoru / "permutasyon_onemi.png", dpi=150)
    plt.close(sekil)


def shap_grafigi(shap_katkilari, islenmis_sinama, sonuc_klasoru):
    rastgele_uretec = np.random.default_rng(42)
    onem_sirasi = np.argsort(np.mean(abs(shap_katkilari), axis=0))
    sekil, eksen = plt.subplots()
    for satir, ozellik_no in enumerate(onem_sirasi):
        renkler = np.clip((islenmis_sinama[:, ozellik_no] + 2) / 4, 0, 1)
        noktalar = eksen.scatter(
            shap_katkilari[:, ozellik_no],
            satir + rastgele_uretec.uniform(-.22, .22, len(shap_katkilari)),
            c=renkler,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=6,
            alpha=.65
        )
    eksen.set_yticks(range(len(onem_sirasi)), [OZELLIKLER[ozellik_no] for ozellik_no in onem_sirasi])
    eksen.set_xlabel("Ridge SHAP katkısı (sayı)")
    sekil.colorbar(noktalar, ax=eksen, ticks=[0, 1]).ax.set_yticklabels(["Düşük", "Yüksek"])
    sekil.tight_layout()
    sekil.savefig(sonuc_klasoru / "ridge_shap.png", dpi=150)
    plt.close(sekil)
