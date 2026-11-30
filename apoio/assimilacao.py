"""Assimilação de dados: modelo de IAF e biomassa com filtro de Kalman por conjunto (Cap. 25)."""
from __future__ import annotations

import numpy as np


# >>> cap25_modelo
def passo(estado, tmed, rs, p, rng=None, ruido=0.0):
    """Um dia do modelo para todos os membros.

    estado: membros × 3 (TT, IAF, biomassa); p: parâmetros, um valor por membro."""
    tt, iaf, w = estado.T
    gd = np.maximum(0.0, tmed - 10.0)
    tt = tt + gd
    cresce = tt < p["tt_pico"]
    d_iaf = np.where(cresce, p["r"] * gd * iaf * (1 - iaf / p["iaf_max"]),
                     -p["senesc"] * gd * iaf)                 # expansão ou senescência
    if rng is not None:
        d_iaf = d_iaf * (1 + ruido * rng.standard_normal(len(iaf)))
    iaf = np.maximum(iaf + d_iaf, 0.01)
    w = w + p["rue"] * (1 - np.exp(-0.5 * iaf)) * 0.48 * rs * 10   # kg/ha
    return np.column_stack([tt, iaf, w])
# <<< cap25_modelo


# >>> cap25_enkf
def atualiza_enkf(estado, obs, sigma_obs, rng, indice=1):
    """Atualização do EnKF com observação perturbada de uma variável (o IAF)."""
    n = len(estado)
    hx = estado[:, indice]
    a = estado - estado.mean(0)
    cov_xh = a.T @ (hx - hx.mean()) / (n - 1)          # covariância estado-obs
    var_h = hx.var(ddof=1)
    ganho = cov_xh / (var_h + sigma_obs ** 2)                   # ganho de Kalman
    obs_pert = obs + sigma_obs * rng.standard_normal(n)   # observações perturbadas
    return estado + np.outer(obs_pert - hx, ganho)
# <<< cap25_enkf
