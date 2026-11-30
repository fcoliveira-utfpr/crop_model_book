"""Previsão dentro da safra com clima observado e análogos históricos (Cap. 27)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# >>> cap27_composto
def clima_composto(c, corte, ano_analogo, dias=200):
    """Clima observado até 'corte'; depois, o clima do mesmo período do ano análogo."""
    corte = pd.Timestamp(corte)
    obs = c.loc[:corte]
    desloc = pd.DateOffset(years=ano_analogo - corte.year)
    futuro = c.loc[corte + desloc + pd.Timedelta(days=1): corte + desloc
                   + pd.Timedelta(days=dias)].copy()
    futuro.index = futuro.index - desloc                      # traz para o ano corrente
    futuro = futuro[~futuro.index.duplicated()]
    return pd.concat([obs, futuro.loc[futuro.index > corte]])
# <<< cap27_composto


# >>> cap27_preve
def previsao_safra(modelo, c, semeadura, corte, anos_analogos):
    """Distribuição da produtividade prevista em 'corte' (uma simulação por análogo)."""
    return np.array([modelo(clima_composto(c, corte, a), semeadura)
                     for a in anos_analogos])
# <<< cap27_preve
