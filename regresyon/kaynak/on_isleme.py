from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import RobustScaler


@dataclass
class IslenmisVeri:
    egitim: np.ndarray
    sinama: np.ndarray
    alt_sinir: pd.Series
    ust_sinir: pd.Series
    carpik_ozellikler: list[str]
    sinama_dolu: pd.DataFrame


def regresyonla_tamamla(egitim, sinama):
    etkin = egitim.notna().any()
    atayici = IterativeImputer(
        estimator=Ridge(alpha=1), max_iter=10, initial_strategy="mean", random_state=42
    )
    egitim_dolu = pd.DataFrame(0.0, index=egitim.index, columns=egitim.columns)
    sinama_dolu = pd.DataFrame(0.0, index=sinama.index, columns=sinama.columns)
    egitim_dolu.loc[:, etkin] = atayici.fit_transform(egitim.loc[:, etkin])
    sinama_dolu.loc[:, etkin] = atayici.transform(sinama.loc[:, etkin])
    return egitim_dolu, sinama_dolu


def hazirla(egitim, sinama):
    alt, ust = egitim.quantile(.01), egitim.quantile(.99)
    carpik = egitim.columns[egitim.skew().abs().gt(1)].tolist()
    egitim_dolu, sinama_dolu = regresyonla_tamamla(egitim, sinama)

    def donustur(tablo):
        tablo = tablo.clip(alt, ust, axis=1)
        tablo[carpik] = np.log1p(tablo[carpik])
        return tablo

    olcek = RobustScaler()

    return IslenmisVeri(
        egitim=olcek.fit_transform(donustur(egitim_dolu)),
        sinama=olcek.transform(donustur(sinama_dolu)),
        alt_sinir=alt,
        ust_sinir=ust,
        carpik_ozellikler=carpik,
        sinama_dolu=sinama_dolu
    )


def vif_hesapla(egitim):
    vif_degerleri = []
    for no in range(egitim.shape[1]):
        hedef = egitim[:, no]
        if np.ptp(hedef) == 0:
            vif_degerleri.append(np.nan)
            continue
        digerleri = np.delete(egitim, no, axis=1)
        r_kare = LinearRegression().fit(digerleri, hedef).score(digerleri, hedef)
        vif_degerleri.append(np.inf if r_kare >= 1 else 1 / (1 - r_kare))
    return vif_degerleri


def islem_ozeti(ham_egitim, veri):
    return pd.DataFrame(
        {
            "ozellik": ham_egitim.columns,
            "VIF": vif_hesapla(veri.egitim),
            "egitim_carpikligi": ham_egitim.skew().values,
            "alt_sinir": veri.alt_sinir.values,
            "ust_sinir": veri.ust_sinir.values,
            "log1p": ham_egitim.columns.isin(veri.carpik_ozellikler),
        }
    )
