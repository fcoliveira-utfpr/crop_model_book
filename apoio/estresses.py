"""Estresses abióticos: calor, geada, excesso de água e CO2 (Cap. 9)."""
from __future__ import annotations

import numpy as np

from .dossel import folha_farquhar


# >>> cap09_calor
def fator_calor(tmax, t_crit=35.0, t_lim=40.0):
    """Fração de flores que viram grãos: 1 até t_crit, 0 a partir de t_lim."""
    return np.clip(1 - (np.asarray(tmax) - t_crit) / (t_lim - t_crit), 0.0, 1.0)


def dano_geada(tmin_ar, delta_folha=2.0, t_inicio=-1.0, t_total=-4.0):
    """Fração da área foliar morta; a folha fica delta_folha °C abaixo do ar."""
    tf = np.asarray(tmin_ar) - delta_folha
    return np.clip((t_inicio - tf) / (t_inicio - t_total), 0.0, 1.0)
# <<< cap09_calor


# >>> cap09_aeracao
def fator_aeracao(theta, cc, sat, limiar=0.5):
    """Falta de oxigênio: cai quando a umidade passa de cc + limiar * (sat - cc)."""
    crit = cc + limiar * (sat - cc)
    return np.clip(1 - (np.asarray(theta) - crit) / (sat - crit), 0.0, 1.0)
# <<< cap09_aeracao


# >>> cap09_co2
def efeito_co2(ca, ca_ref=400.0, razao_ci=0.7, par=300.0):
    """Multiplicadores de fotossíntese e de condutância estomática pelo modelo de
    Farquhar, mantendo Ci/Ca constante (folha C3, 25 °C)."""
    a = folha_farquhar(razao_ci * ca, par)[0] + 1.0          # bruta (soma Rd = 1)
    a0 = folha_farquhar(razao_ci * ca_ref, par)[0] + 1.0
    f_fot = a / a0
    f_cond = f_fot * ca_ref / ca                             # gs proporcional a A/Ca
    return f_fot, f_cond
# <<< cap09_co2
