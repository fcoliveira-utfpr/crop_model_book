"""Desenvolvimento fenológico: funções de temperatura, fotoperíodo e dias fototermais (Cap. 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# >>> cap04_temperatura
def f_linear(T, tb, to1, to2, tm):
    """Trapezoidal (curva LIN do DSSAT): 0 em tb, 1 entre to1 e to2, 0 em tm."""
    T = np.asarray(T, dtype=float)
    sobe = (T - tb) / (to1 - tb)
    desce = 1 - (T - to2) / (tm - to2)
    return np.clip(np.minimum(sobe, np.minimum(1.0, desce)), 0.0, 1.0)


def f_beta(T, tb, to, tm):
    """Função beta de Yan e Hunt (1999): 1 em to, 0 em tb e tm."""
    T = np.clip(np.asarray(T, dtype=float), tb, tm)
    return ((tm - T) / (tm - to)) * ((T - tb) / (to - tb)) ** ((to - tb) / (tm - to))


def f_wang_engel(T, tb, to, tm):
    """Função de Wang e Engel (1998)."""
    T = np.clip(np.asarray(T, dtype=float), tb, tm)
    a = np.log(2) / np.log((tm - tb) / (to - tb))
    x = (T - tb) ** a
    return (2 * x * (to - tb) ** a - x ** 2) / (to - tb) ** (2 * a)
# <<< cap04_temperatura


# >>> cap04_horaria
def temperatura_horaria(tmax, tmin):
    """24 temperaturas horárias por um seno com mínimo às 6 h e máximo às 14 h."""
    h = np.arange(24)
    onda = np.where((h >= 6) & (h <= 14),
                    -np.cos(np.pi * (h - 6) / 8),          # sobe das 6 às 14 h
                    np.cos(np.pi * ((h - 14) % 24) / 16))  # desce das 14 às 6 h
    tmed, amp = (tmax + tmin) / 2, (tmax - tmin) / 2
    return tmed[..., None] + amp[..., None] * onda
# <<< cap04_horaria


# >>> cap04_fotoperiodo
def fotoperiodo(lat, doy, crepusculo=True):
    """Duração do dia (h); com crepúsculo civil (sol 6° abaixo do horizonte)."""
    dec = 0.4093 * np.sin(0.0172 * (np.asarray(doy) - 82.2))       # declinação (rad)
    fi = np.radians(lat)
    h0 = np.radians(-6.0 if crepusculo else -0.833)                # altura do sol
    cosw = (np.sin(h0) - np.sin(fi) * np.sin(dec)) / (np.cos(fi) * np.cos(dec))
    return 24 / np.pi * np.arccos(np.clip(cosw, -1, 1))


def f_fotoperiodo(dl, csdl, ppsen, minimo=0.0):
    """Planta de dia curto: 1 até o dia crítico CSDL; cai PPSEN por hora acima dele."""
    return np.clip(1 - ppsen * (np.asarray(dl) - csdl), minimo, 1.0)
# <<< cap04_fotoperiodo


TEMP_SOJA = {"veg": (7, 28, 35, 45), "rep1": (6, 26, 30, 45), "rep2": (-15, 26, 34, 45)}


# >>> cap04_fenologia
def fenologia_soja(clima, lat, semeadura, csdl, ppsen, em_fl, fl_sd, sd_pm,
                   tt_emergencia=60.0):
    """Fenologia simplificada do CROPGRO-Soybean em dias fototermais.

    Retorna os dias após a emergência em que a soja atinge R1, R5 e R8.
    """
    c = clima.loc[pd.Timestamp(semeadura):]
    th = temperatura_horaria(c.tmax.values, c.tmin.values)          # dias × 24 h
    dl = fotoperiodo(lat, c.index.dayofyear.values)
    fases = [("R1", "veg", em_fl, True), ("R5", "rep1", fl_sd, True),
             ("R8", "rep2", sd_pm, False)]
    gd = np.cumsum(np.maximum(0, (c.tmax.values + c.tmin.values) / 2 - 10))
    i = int(np.searchsorted(gd, tt_emergencia))                     # emergência
    emerg, datas, soma, k = i, {}, 0.0, 0
    while k < len(fases) and i < len(c):
        nome, tf, duracao, sente_fp = fases[k]
        ft = f_linear(th[i], *TEMP_SOJA[tf]).mean()                 # média das 24 h
        fp = f_fotoperiodo(dl[i], csdl, ppsen) if sente_fp else 1.0
        soma += ft * fp                                             # dia fototermal
        if soma >= duracao:
            datas[nome], soma, k = i - emerg, 0.0, k + 1
        i += 1
    datas["emergencia"] = c.index[emerg]
    return datas
# <<< cap04_fenologia


def coef_gmr(gmr: float, tabela: pd.DataFrame) -> dict:
    """Coeficientes de fenologia por interpolação na tabela GMR (CROPGRO_soybean_br)."""
    cols = ["csdl", "ppsen", "em-fl", "fl-sd", "sd-pm"]
    v = {c: float(np.interp(gmr, tabela.rmg, tabela[c])) for c in cols}
    return {"csdl": v["csdl"], "ppsen": v["ppsen"], "em_fl": v["em-fl"],
            "fl_sd": v["fl-sd"], "sd_pm": v["sd-pm"]}


# >>> cap06_dvs
def dvs_soja(clima, lat, semeadura, csdl, ppsen, em_fl, fl_sd, sd_pm,
             tt_emergencia=60.0):
    """Estádio de desenvolvimento diário (DVS): 0 na emergência, 1 em R1, 2 em R8."""
    c = clima.loc[pd.Timestamp(semeadura):]
    th = temperatura_horaria(c.tmax.values, c.tmin.values)
    fp = f_fotoperiodo(fotoperiodo(lat, c.index.dayofyear.values), csdl, ppsen)
    gd = np.cumsum(np.maximum(0, c.tmed.values - 10))
    rep = fl_sd + sd_pm                                  # duração de R1 a R8
    dvs, d = np.full(len(c), np.nan), 0.0
    for i in range(int(np.searchsorted(gd, tt_emergencia)), len(c)):
        if d < 1:                                        # emergência a R1
            d += f_linear(th[i], *TEMP_SOJA["veg"]).mean() * fp[i] / em_fl
        elif d < 1 + fl_sd / rep:                        # R1 a R5
            d += f_linear(th[i], *TEMP_SOJA["rep1"]).mean() * fp[i] / rep
        else:                                            # R5 a R8
            d += f_linear(th[i], *TEMP_SOJA["rep2"]).mean() / rep
        dvs[i] = min(d, 2.0)
        if d >= 2:
            break
    return pd.Series(dvs, index=c.index).dropna()
# <<< cap06_dvs
