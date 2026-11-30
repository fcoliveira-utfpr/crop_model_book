"""Decisão sob risco: margem, equivalente certo, CVaR (Cap. 28)."""
from __future__ import annotations

import numpy as np


# >>> cap28_risco
def equivalente_certo(x, a):
    """Equivalente certo com utilidade exponencial (aversão absoluta constante a)."""
    x = np.asarray(x, float)
    if a == 0:
        return x.mean()
    return -np.log(np.mean(np.exp(-a * (x - x.mean())))) / a + x.mean()


def cvar(x, alfa=0.10):
    """Valor em risco condicional: média dos piores alfa dos resultados."""
    x = np.sort(np.asarray(x, float))
    return x[: max(1, int(np.ceil(alfa * len(x))))].mean()
# <<< cap28_risco
