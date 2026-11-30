"""Bases de treino para redes neurais: séries diárias por safra e a produtividade simulada (Caps. 21 e 22)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dados import LOCAIS, clima
from .simple import SOJA, Solo, simple

CANAIS = ["tmax", "tmin", "rs", "pr", "eto"]


# >>> cap21_base
def base_simple(locais, anos, semeaduras, antes=30, depois=150, cultura=SOJA):
    """Série diária (safras × canais × dias) e Yw do SIMPLE para cada safra."""
    seq, alvo, meta = [], [], []
    for loc in locais:
        c = clima(loc, "1961-01-01", "2020-07-31")
        for ano in anos:
            for sem in semeaduras:
                s = pd.Timestamp(f"{ano}-{sem}")
                ini = s - pd.Timedelta(days=antes)
                janela = c.loc[ini: s + pd.Timedelta(days=depois - 1)]
                if len(janela) != antes + depois:
                    continue
                y = simple(c, s, cultura, Solo(rzd=1000)).produtividade.iloc[-1]
                seq.append(janela[CANAIS].values.T)
                alvo.append(y)
                meta.append((loc, ano, sem))
    meta = pd.DataFrame(meta, columns=["local", "ano", "semeadura"])
    return np.array(seq, dtype=np.float32), np.array(alvo, dtype=np.float32), meta
# <<< cap21_base


def resumos(seq, antes=30, janelas=(0, 30, 60, 90, 120, 150)):
    """Médias dos canais em janelas de 30 dias (atributos para a rede densa)."""
    a = [seq[:, :, antes + i: antes + j].mean(axis=2) for i, j in zip(janelas[:-1], janelas[1:])]
    return np.concatenate(a, axis=1)
