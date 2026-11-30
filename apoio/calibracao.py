"""Calibração: verossimilhança, Metropolis, emcee e GLUE para a fenologia da soja (Cap. 18)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fenologia import TEMP_SOJA, coef_gmr, f_linear, fotoperiodo, temperatura_horaria


# >>> cap18_prepara
def prepara(obs, clima, lat, tabela, dias=260, tt_emergencia=60.0):
    """Pré-calcula, por registro, os fatores diários de temperatura e o fotoperíodo
    desde a emergência, e os coeficientes nacionais do seu GMR."""
    reg = []
    for r in obs.itertuples():
        c = clima.loc[pd.Timestamp(r.data_semeadura):].iloc[:dias]
        gd = np.cumsum(np.maximum(0, c.tmed.values - 10))
        c = c.iloc[int(np.searchsorted(gd, tt_emergencia)):]      # da emergência
        th = temperatura_horaria(c.tmax.values, c.tmin.values)
        ft = {f: f_linear(th, *TEMP_SOJA[f]).mean(axis=1) for f in TEMP_SOJA}
        reg.append(dict(ft=ft, dl=fotoperiodo(lat, c.index.dayofyear.values),
                        k=coef_gmr(r.gmr, tabela), obs=r.ve_r8))
    return reg
# <<< cap18_prepara


# >>> cap18_simula
def ciclo(reg, esc_veg, esc_rep, r7_r8):
    """Dias da emergência a R8 para todos os registros (versão vetorizada do Cap. 4)."""
    out = np.empty(len(reg))
    for i, g in enumerate(reg):
        k = g["k"]
        fp = np.clip(1 - k["ppsen"] * (g["dl"] - k["csdl"]), 0, 1)
        d1 = int(np.searchsorted(np.cumsum(g["ft"]["veg"] * fp), esc_veg * k["em_fl"]))
        d2 = d1 + int(np.searchsorted(np.cumsum((g["ft"]["rep1"] * fp)[d1:]),
                                      esc_rep * k["fl_sd"]))
        d3 = d2 + int(np.searchsorted(np.cumsum(g["ft"]["rep2"][d2:]),
                                      esc_rep * k["sd_pm"]))
        out[i] = d3 + r7_r8
    return out
# <<< cap18_simula


# >>> cap18_posteriori
LIM = {"esc_veg": (0.5, 2.5), "esc_rep": (0.5, 2.5), "r7_r8": (0.0, 25.0),
       "log_sigma": (np.log(1.0), np.log(40.0))}


def log_posteriori(theta, reg, obs):
    """Priori uniforme nas faixas LIM; verossimilhança normal com sigma estimado."""
    for v, (a, b) in zip(theta, LIM.values()):
        if not a <= v <= b:
            return -np.inf
    esc_veg, esc_rep, r7_r8, log_s = theta
    e = ciclo(reg, esc_veg, esc_rep, r7_r8) - obs
    s = np.exp(log_s)
    return -len(e) * np.log(s) - 0.5 * np.sum(e ** 2) / s ** 2
# <<< cap18_posteriori


# >>> cap18_metropolis
def metropolis(logp, x0, passo, n, rng):
    """Metropolis com passo gaussiano; devolve a cadeia e a taxa de aceitação."""
    x, lp, cadeia, aceitos = np.array(x0, float), logp(x0), [], 0
    for _ in range(n):
        prop = x + passo * rng.standard_normal(len(x))
        lp_prop = logp(prop)
        if np.log(rng.uniform()) < lp_prop - lp:      # aceita com prob. min(1, razão)
            x, lp, aceitos = prop, lp_prop, aceitos + 1
        cadeia.append(x.copy())
    return np.array(cadeia), aceitos / n
# <<< cap18_metropolis


# >>> cap18_glue
def glue(reg, obs, n, rng, limiar_nse=0.5):
    """GLUE: amostra a priori, mede NSE e guarda os conjuntos 'comportamentais'."""
    amostra = np.column_stack([rng.uniform(a, b, n) for a, b in list(LIM.values())[:3]])
    var = np.sum((obs - obs.mean()) ** 2)
    nse = np.array([1 - np.sum((ciclo(reg, *t) - obs) ** 2) / var for t in amostra])
    ok = nse > limiar_nse
    peso = nse[ok] - limiar_nse
    return amostra[ok], peso / peso.sum(), nse
# <<< cap18_glue
