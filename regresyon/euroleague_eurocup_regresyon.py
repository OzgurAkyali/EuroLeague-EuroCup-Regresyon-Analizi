from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .kaynak import degerlendirme, gorsellestirme, modeller, on_isleme, veri_hazirlama
else:
    from kaynak import degerlendirme, gorsellestirme, modeller, on_isleme, veri_hazirlama

PROJE_KLASORU = Path(__file__).resolve().parent
VERI_KLASORU = PROJE_KLASORU.parent
SONUC_KLASORU = PROJE_KLASORU / "sonuclar"


def sezonlari_ayir(maclar):
    egitim_bolumu = pd.Series(False, index=maclar.index)
    for yil, sezon in maclar.groupby("sezon_yili", sort=True):
        gunluk_birikim = sezon.groupby("date").size().cumsum().iloc[:-1]
        if gunluk_birikim.empty:
            raise ValueError(f"{yil} sezonunu tarih sırasıyla bölmek için en az iki maç günü gerekir.")
        son_gun = (gunluk_birikim / len(sezon) - .85).abs().idxmin()
        egitim_bolumu.loc[sezon.index] = sezon.date.le(son_gun)
        sinama = sezon[sezon.date.gt(son_gun)]
        egitim = maclar[egitim_bolumu]

        assert egitim.date.max() < sinama.date.min()
        ayrim = dict(
            sezon_yili=yil,
            son_egitim_gunu=son_gun,
            sezonda_egitim=len(sezon) - len(sinama),
            birikimli_egitim=len(egitim),
            test=len(sinama)
        )
        yield egitim, sinama, ayrim


def deneyi_calistir():
    SONUC_KLASORU.mkdir(exist_ok=True)
    maclar = veri_hazirlama.mac_tablosu(VERI_KLASORU, SONUC_KLASORU)
    maclar = veri_hazirlama.gecen_sezonu_ekle(maclar, VERI_KLASORU)
    ozellikler = veri_hazirlama.OZELLIKLER
    tahminler, islemler, katkilar, olcekli_girdiler = [], [], [], []
    ayrimlar, tum_secimler, senaryolar = [], [], []
    toplam_onem = None

    for egitim, sinama, ayrim in sezonlari_ayir(maclar):
        yil = ayrim["sezon_yili"]
        ayrimlar.append(ayrim)
        secilen, secimler = modeller.modelleri_sec(egitim, yil)
        tum_secimler.extend(secimler)

        veri = on_isleme.hazirla(egitim[ozellikler], sinama[ozellikler])
        islem = on_isleme.islem_ozeti(egitim[ozellikler], veri)
        islemler.append(islem.assign(sezon_yili=yil))
        modeller.modelleri_egit(secilen, veri.egitim, egitim.skor_farki)
        tablo = degerlendirme.mac_tahminleri(secilen, veri, egitim.skor_farki, sinama)
        tahminler.append(tablo)

        onem = gorsellestirme.permutasyon_onemi(secilen, veri.sinama, sinama.skor_farki)
        agirlikli = onem * len(sinama)
        toplam_onem = agirlikli if toplam_onem is None else toplam_onem + agirlikli
        katkilar.append(
            gorsellestirme.ridge_shap(secilen["Ridge"], veri.egitim, veri.sinama, tablo["Ridge"])
        )
        olcekli_girdiler.append(veri.sinama)
        senaryolar.append(
            degerlendirme.ortak_etki(secilen["Random Forest"], veri.egitim, veri.sinama, yil)
        )
        print(f"{yil} sezonu tamamlandı.", flush=True)

    pd.DataFrame(tum_secimler).to_csv(SONUC_KLASORU / "ayar_dogrulama.csv", index=False)
    pd.DataFrame(senaryolar).to_csv(SONUC_KLASORU / "ortak_etki.csv", index=False)
    pd.DataFrame(ayrimlar).to_csv(SONUC_KLASORU / "sezon_ayrimlari.csv", index=False)
    pd.concat(islemler).to_csv(SONUC_KLASORU / "on_isleme.csv", index=False)
    tahmin_tablosu = pd.concat(tahminler, ignore_index=True)
    assert tahmin_tablosu.game_id.is_unique
    onem_tablosu = toplam_onem / len(tahmin_tablosu)

    karsilastirma_tablosu = degerlendirme.modelleri_karsilastir(
        tahmin_tablosu, list(onem_tablosu.columns)
    )
    karsilastirma_tablosu.to_csv(SONUC_KLASORU / "model_karsilastirma.csv", index=False)
    tahmin_tablosu.to_csv(SONUC_KLASORU / "test_tahminleri.csv", index=False)

    gorsellestirme.gercek_tahmin_grafigi(tahmin_tablosu, SONUC_KLASORU)
    gorsellestirme.permutasyon_grafigi(onem_tablosu, SONUC_KLASORU)
    gorsellestirme.shap_grafigi(np.vstack(katkilar), np.vstack(olcekli_girdiler), SONUC_KLASORU)
    egitim_sayisi = sum(ayrim["sezonda_egitim"] for ayrim in ayrimlar)
    print(f"Eğitim bölümleri: {egitim_sayisi}, test: {len(tahmin_tablosu)}")
    print(karsilastirma_tablosu.round(3).to_string(index=False))


if __name__ == "__main__":
    deneyi_calistir()
