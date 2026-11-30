"""Modelo da zona agroecológica da FAO com a biblioteca agrometeorologiapy (Cap. 11)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from agrometeorologiapy import (balanco_hidrico_cultura, produtividade_atingivel,
                                produtividade_potencial)

# >>> cap11_fases
FASES = ["estabelecimento", "vegetativo", "floracao", "enchimento", "maturacao"]
LIMITES = [0.10, 0.45, 0.60, 0.90, 1.00]        # fração da soma térmica no fim da fase
KC = [0.40, 0.80, 1.20, 1.05, 0.60]             # coeficiente de cultura por fase
KY_DK = [0.4, 0.4, 1.5, 0.5, 0.2]               # Doorenbos e Kassam (1979)
KY_CAL = [0.4, 0.45, 0.51, 0.16, 0.2]           # calibrado com o IBGE (milho_oeste)
# <<< cap11_fases


# >>> cap11_mza
def mza_milho(clima, lat, semeadura, dta=128.0, gd_ciclo=1450.0, tb=10.0,
              iaf=5.0, cc=0.45, ky=KY_CAL):
    """PP e PA do milho por MZA-FAO; dta em mm de água disponível por metro."""
    c = clima.loc[pd.Timestamp(semeadura):].copy()
    gd = np.cumsum(np.maximum(0, c.tmed.values - tb)) / gd_ciclo
    n = int(np.searchsorted(gd, 1.0)) + 1                     # dias do ciclo
    c, gd = c.iloc[:n], gd[:n]
    fase = np.minimum(np.searchsorted(LIMITES, gd), 4)          # índice da fase
    pp = produtividade_potencial(c.rename(columns={"tmed": "Tmed", "rs": "Qg"}),
                                 lat=lat, rota="C4", IAF=iaf, Cc=cc, intervalo="d",
                                 semeadura=c.index[0], ciclo=n).attrs["PPf"]
    raiz = np.clip(0.3 + 0.7 * gd / 0.45, 0.3, 1.0)             # m, até o florescimento
    bh = balanco_hidrico_cultura(pd.DataFrame({
        "Chuva": c.pr.values, "ETc": c.eto.values * np.take(KC, fase),
        "CAD": raiz * dta}))
    pa = produtividade_atingivel(pp, bh.ETR.values, bh.ETc.values, ky=list(ky),
                                 fase=[FASES[i] for i in fase])
    return dict(pp=pp, pa=pa.attrs["PA"], ciclo=n,
                etr_etc=(pa["ETR/ETc"].values if "ETR/ETc" in pa else None))
# <<< cap11_mza
