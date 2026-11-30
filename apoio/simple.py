"""O modelo SIMPLE (Zhao et al., 2019) em Python (Cap. 10).

Biomassa = Rs × fSolar × RUE × f(CO2) × f(Temp) × min(f(Heat), f(Water)).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


# >>> cap10_parametros
@dataclass
class Cultura:
    """Os 13 parâmetros de cultura do SIMPLE."""
    tsum: float        # soma térmica da semeadura à maturação (°C d)
    hi: float          # índice de colheita
    i50a: float        # soma térmica até 50% de interceptação no crescimento (°C d)
    i50b: float        # soma térmica antes da maturação com 50% na senescência (°C d)
    tbase: float       # temperatura base (°C)
    topt: float        # temperatura ótima (°C)
    rue: float         # eficiência de uso da radiação (g MJ-1 de radiação global)
    i50maxh: float     # aumento máximo diário de I50B por calor (°C d)
    i50maxw: float     # aumento máximo diário de I50B por seca (°C d)
    maxt: float        # início do estresse por calor (°C)
    extremet: float    # temperatura em que o estresse por calor é total (°C)
    s_co2: float       # sensibilidade da RUE ao CO2 (ppm-1)
    s_water: float     # sensibilidade da RUE ao índice de seca ARID
    fsolar_max: float = 0.95


@dataclass
class Solo:
    awc: float = 0.13      # água disponível (m3 m-3)
    rcn: float = 75.0      # curva-número do escoamento
    ddc: float = 0.3       # coeficiente de drenagem profunda
    rzd: float = 800.0     # profundidade das raízes (mm)
# <<< cap10_parametros


# >>> cap10_valores
SOJA = Cultura(tsum=1900, hi=0.40, i50a=480, i50b=300, tbase=10, topt=25, rue=0.95,
               i50maxh=25, i50maxw=25, maxt=36, extremet=42, s_co2=0.0007, s_water=1.0)
MILHO = Cultura(tsum=1450, hi=0.50, i50a=450, i50b=250, tbase=8, topt=28, rue=1.8,
                i50maxh=100, i50maxw=12, maxt=35, extremet=42, s_co2=0.0001,
                s_water=1.2)
# <<< cap10_valores


# >>> cap10_fatores
def f_temp(t, c):
    return np.clip((t - c.tbase) / (c.topt - c.tbase), 0.0, 1.0)


def f_calor(tmax, c):
    return np.clip(1 - (tmax - c.maxt) / (c.extremet - c.maxt), 0.0, 1.0)


def f_co2(co2, c):
    return 1 + c.s_co2 * (min(co2, 700.0) - 350.0) if co2 > 350 else 1.0


def f_solar(tt, i50b, c):
    """Interceptação: logística crescente até o pico e decrescente na senescência."""
    cresce = c.fsolar_max / (1 + np.exp(-0.01 * (tt - c.i50a)))
    senesce = c.fsolar_max / (1 + np.exp(0.01 * (tt - (c.tsum - i50b))))
    return min(cresce, senesce)
# <<< cap10_fatores


# >>> cap10_arid
def passo_arid(paw, chuva, eto, s):
    """Balanço do índice ARID (Woli et al., 2012); paw em mm na zona das raízes."""
    cap = s.awc * s.rzd                                   # mm
    sret = 25400 / s.rcn - 254
    runoff = ((chuva - 0.2 * sret) ** 2 / (chuva + 0.8 * sret)
              if chuva > 0.2 * sret else 0.0)
    paw = paw + chuva - runoff
    dren = s.ddc * max(0.0, paw - cap)                    # drenagem profunda
    paw -= dren
    tran = min(0.096 * paw, eto)                          # absorção pelas raízes
    paw -= tran
    arid = 1 - tran / eto if eto > 0 else 0.0
    return paw, arid
# <<< cap10_arid


# >>> cap10_simula
def simple(clima, semeadura, c: Cultura, s: Solo = Solo(), co2=400.0, irrigado=False):
    """Simula uma safra; retorna a série diária (biomassa em kg/ha)."""
    d = clima.loc[pd.Timestamp(semeadura):]
    tt, biomassa, i50b, paw = 0.0, 0.0, c.i50b, s.awc * s.rzd
    linhas = []
    for data, r in d.iterrows():
        tt += max(0.0, r.tmed - c.tbase)
        paw, arid = passo_arid(paw, r.pr, r.eto, s)
        fw = 1.0 if irrigado else max(0.0, 1 - c.s_water * arid)
        fh = f_calor(r.tmax, c)
        i50b += c.i50maxh * (1 - fh) + c.i50maxw * (1 - fw)   # senescência antecipada
        fs = f_solar(tt, i50b, c)
        taxa = r.rs * fs * c.rue * f_co2(co2, c) * f_temp(r.tmed, c) * min(fh, fw)
        biomassa += 10 * taxa                                 # g m-2 -> kg ha-1
        linhas.append((data, tt, fs, fw, fh, biomassa))
        if tt >= c.tsum:
            break
    out = pd.DataFrame(linhas, columns=["data", "tt", "fsolar", "fagua", "fcalor",
                                        "biomassa"]).set_index("data")
    out["produtividade"] = c.hi * out.biomassa
    return out
# <<< cap10_simula
