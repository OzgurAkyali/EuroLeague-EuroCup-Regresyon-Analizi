import numpy as np
import pandas as pd

FORM_OZELLIKLERI = [
    f"{taraf}_{istatistik}" for taraf in ("a", "b") for istatistik in ("atilan", "yenen")
]
OZELLIKLER = FORM_OZELLIKLERI + [
    f"{taraf}_eski_{alan}" for taraf in ("a", "b") for alan in ("sayi", "verim")
]
OZELLIKLER += [f"{taraf}_uzun_{alan}" for taraf in ("a", "b") for alan in ("atilan", "yenen")]


def mac_tablosu(veri_klasoru, sonuc_klasoru):
    turnuva_tablolari = []
    for turnuva in ("EuroLeague", "EuroCup"):
        dosya_yolu = veri_klasoru / f"{turnuva.lower()}_header.csv"
        turnuva_tablolari.append(pd.read_csv(dosya_yolu, parse_dates=["date"]).assign(turnuva=turnuva))
    maclar = pd.concat(turnuva_tablolari, ignore_index=True)
    gerekli_sutunlar = ["game_id", "date", "season_code", "team_id_a", "team_id_b", "score_a", "score_b"]
    if maclar[gerekli_sutunlar].isna().any().any() or maclar.game_id.duplicated().any():
        raise ValueError("Maç anahtarları veya skorları kontrol edilmeli.")
    sezon_baslangici = maclar.season_code.str[1:].astype(int)
    maclar["sezon_yili"] = sezon_baslangici
    tarih_uygun = (maclar.date.dt.year - sezon_baslangici).isin([0, 1])
    maclar.loc[~tarih_uygun, gerekli_sutunlar].to_csv(
        sonuc_klasoru / "sezon_tarihi_uyusmayan.csv", index=False
    )
    maclar = maclar.loc[tarih_uygun].sort_values(["date", "game_id"]).reset_index(drop=True)
    takim_tablolari = []
    for taraf, rakip in [("a", "b"), ("b", "a")]:
        sutunlar = [
            "game_id", "date", "sezon_yili", f"team_id_{taraf}", f"score_{taraf}", f"score_{rakip}"
        ]
        alt_tablo = maclar[sutunlar].copy()
        alt_tablo.columns = ["game_id", "date", "sezon_yili", "team", "atilan", "yenen"]
        alt_tablo["side"] = taraf
        takim_tablolari.append(alt_tablo)
    takim_maclari = pd.concat(takim_tablolari).sort_values(["date", "game_id"])
    if takim_maclari.duplicated(["date", "team"]).any():
        raise ValueError("Aynı gün birden çok maçı olan takım var. Saat sırası kontrol edilmeli.")
    for istatistik in ("atilan", "yenen"):
        takim_maclari[f"uzun_{istatistik}"] = takim_maclari.groupby("team")[istatistik].transform(
            lambda sayilar: sayilar.shift(1).expanding().mean()
        )
        takim_maclari[istatistik] = takim_maclari.groupby(
            ["sezon_yili", "team"]
        )[istatistik].transform(lambda sayilar: sayilar.shift(1).expanding().mean())
    mac_form_tablosu = takim_maclari.pivot(
        index="game_id", columns="side", values=["atilan", "yenen", "uzun_atilan", "uzun_yenen"]
    )
    mac_form_tablosu.columns = [
        f"{taraf}_{istatistik}" for istatistik, taraf in mac_form_tablosu.columns
    ]
    return maclar.join(mac_form_tablosu, on="game_id").assign(skor_farki=maclar.score_a - maclar.score_b)


def gecen_sezonu_ekle(maclar, veri_klasoru):
    dosyalar = [veri_klasoru / f"{ad}_teams.csv" for ad in ("eurocup", "euroleague")]
    sutunlar = ["season_code", "team_id", "games_played", "points", "valuation"]
    eski = pd.concat([pd.read_csv(dosya, usecols=sutunlar) for dosya in dosyalar])
    eski["sezon_yili"] = eski.season_code.str[1:].astype(int) + 1
    eski = eski.groupby(["sezon_yili", "team_id"])[
        ["points", "valuation", "games_played"]
    ].sum(min_count=1)
    eski = eski[["points", "valuation"]].div(eski.games_played.replace(0, np.nan), axis=0).reset_index()
    for taraf in ("a", "b"):
        adlar = {
            "team_id": f"team_id_{taraf}",
            "points": f"{taraf}_eski_sayi",
            "valuation": f"{taraf}_eski_verim"
        }
        maclar = maclar.merge(
            eski.rename(columns=adlar),
            on=["sezon_yili", adlar["team_id"]],
            how="left",
            validate="many_to_one"
        )
    return maclar
