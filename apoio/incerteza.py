"""Incerteza: conjuntos de modelos, intervalos conformes por blocos, PIT e CRPS (Cap. 19)."""
from __future__ import annotations

import numpy as np
from scipy import stats


# >>> cap19_crps
def crps_normal(y, mu, sigma):
    """CRPS de uma previsão normal N(mu, sigma²) para a observação y."""
    z = (np.asarray(y) - mu) / sigma
    termo = z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z)
    return sigma * (termo - 1 / np.sqrt(np.pi))


def pit(y, mu, sigma):
    """Transformada integral de probabilidade: uniforme se a previsão é calibrada."""
    return stats.norm.cdf((np.asarray(y) - mu) / sigma)
# <<< cap19_crps


# >>> cap19_conforme
def intervalo_conforme(residuos_calibracao, alfa=0.10):
    """Meia-largura do intervalo conforme: quantil corrigido dos resíduos absolutos."""
    r = np.sort(np.abs(residuos_calibracao))
    n = len(r)
    k = int(np.ceil((n + 1) * (1 - alfa))) - 1
    return r[min(k, n - 1)]
# <<< cap19_conforme
