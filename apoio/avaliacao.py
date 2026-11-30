"""Avaliação de modelos: métricas, decomposição do erro, tendência e validação (Cap. 16)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# >>> cap16_metricas
def metricas(obs, sim):
    """RMSE, MAE, viés, r, d de Willmott, NSE e KGE."""
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    e = s - o
    om = o.mean()
    r = np.corrcoef(o, s)[0, 1]
    d = 1 - (e ** 2).sum() / ((np.abs(s - om) + np.abs(o - om)) ** 2).sum()
    nse = 1 - (e ** 2).sum() / ((o - om) ** 2).sum()
    alfa, beta = s.std() / o.std(), s.mean() / om
    kge = 1 - np.sqrt((r - 1) ** 2 + (alfa - 1) ** 2 + (beta - 1) ** 2)
    return dict(rmse=np.sqrt((e ** 2).mean()), mae=np.abs(e).mean(), vies=e.mean(),
                r=r, d=d, nse=nse, kge=kge)


def decomposicao(obs, sim):
    """MSD = SB + SDSD + LCS (Kobayashi e Salam, 2000)."""
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    sb = (s.mean() - o.mean()) ** 2                       # viés ao quadrado
    sdsd = (s.std() - o.std()) ** 2                       # diferença de variabilidade
    r = np.corrcoef(o, s)[0, 1]
    lcs = 2 * s.std() * o.std() * (1 - r)                 # falta de correlação
    return dict(msd=((s - o) ** 2).mean(), sb=sb, sdsd=sdsd, lcs=lcs)
# <<< cap16_metricas


# >>> cap16_tendencia
def anomalia(df, col="prod", grupo="cod_ibge", tempo="safra"):
    """Retira a tendência linear de cada município; anomalia em % da tendência."""
    def um(g):
        b, a = np.polyfit(g[tempo], g[col], 1)
        tend = a + b * g[tempo]
        return 100 * (g[col] - tend) / tend
    return df.groupby(grupo, group_keys=False).apply(um)
# <<< cap16_tendencia
