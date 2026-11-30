"""Radiação no dossel, fotossíntese de folha e de dossel, respiração (Cap. 5).

A integração no dossel segue as rotinas ASTRO, TOTASS e ASSIM do WOFOST/SUCROS
(Goudriaan e van Laar, 1994), com unidades do WOFOST: AMAX em kg CO2 ha-1 h-1,
EFF em kg CO2 ha-1 h-1 por J m-2 s-1.
"""
from __future__ import annotations

import numpy as np

XG = np.array([0.1127017, 0.5, 0.8872983])       # pontos de Gauss em [0, 1]
WG = np.array([0.2777778, 0.4444444, 0.2777778])   # pesos


# >>> cap05_folha
def folha_exponencial(par_abs, amax=29.0, eff=0.40):
    """Fotossíntese bruta da folha (kg CO2 ha-1 h-1): curva exponencial negativa."""
    return amax * (1 - np.exp(-eff * np.asarray(par_abs) / amax))


def folha_farquhar(ci, par_abs, vcmax=80.0, jmax=136.0, rd=1.0):
    """Assimilação líquida de folha C3 a 25 °C (µmol m-2 s-1), Farquhar et al."""
    gama, kc, ko, o2 = 42.75, 404.9, 278.4, 210.0       # µmol/mol, µmol/mol, mmol/mol
    ac = vcmax * (ci - gama) / (ci + kc * (1 + o2 / ko))  # limitada pela Rubisco
    i2 = 0.85 * 0.5 * 4.57 * np.asarray(par_abs)          # W m-2 -> elétrons
    j = (i2 + jmax - np.sqrt((i2 + jmax) ** 2 - 2.8 * i2 * jmax)) / 1.4   # θ = 0,7
    aj = j * (ci - gama) / (4 * ci + 8 * gama)            # limitada pela RuBP
    return np.minimum(ac, aj) - rd, ac - rd, aj - rd
# <<< cap05_folha


def astro(doy, lat, rs_mj):
    """Variáveis astronômicas do dia (rotina ASTRO do WOFOST)."""
    dec = -np.arcsin(np.sin(np.radians(23.45)) * np.cos(2 * np.pi * (doy + 10) / 365))
    sinld = np.sin(np.radians(lat)) * np.sin(dec)
    cosld = np.cos(np.radians(lat)) * np.cos(dec)
    aob = np.clip(sinld / cosld, -1, 1)
    dayl = 12 * (1 + 2 * np.arcsin(aob) / np.pi)
    raiz = np.sqrt(1 - aob ** 2)
    dsinb = 3600 * (dayl * sinld + 24 * cosld * raiz / np.pi)
    dsinbe = 3600 * (dayl * (sinld + 0.4 * (sinld ** 2 + 0.5 * cosld ** 2))
                     + 12 * cosld * (2 + 3 * 0.4 * sinld) * raiz / np.pi)
    sc = 1370 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    angot = sc * dsinb                                   # J m-2 d-1 no topo da atmosfera
    atmtr = rs_mj * 1e6 / angot                          # transmissividade
    frdif = np.where(atmtr > 0.75, 0.23, np.where(atmtr > 0.35, 1.33 - 1.46 * atmtr,
                     np.where(atmtr > 0.07, 1 - 2.3 * (atmtr - 0.07) ** 2, 1.0)))
    difpp = frdif * atmtr * 0.5 * sc
    return dict(dayl=dayl, sinld=sinld, cosld=cosld, dsinbe=dsinbe, difpp=difpp,
                atmtr=atmtr, frdif=frdif)


# >>> cap05_assim
def assim(amax, eff, iaf, kdif, sinb, pardir, pardif, scv=0.2):
    """Fotossíntese instantânea do dossel: 3 camadas, folhas ao sol e à sombra."""
    refh = (1 - np.sqrt(1 - scv)) / (1 + np.sqrt(1 - scv))
    refs = refh * 2 / (1 + 1.6 * sinb)                   # refletância do dossel
    kdirbl = (0.5 / sinb) * kdif / (0.8 * np.sqrt(1 - scv))
    kdirt = kdirbl * np.sqrt(1 - scv)
    total = 0.0
    for x, w in zip(XG, WG):
        laic = iaf * x                                    # IAF acima da camada
        visdf = (1 - refs) * pardif * kdif * np.exp(-kdif * laic)
        vist = (1 - refs) * pardir * kdirt * np.exp(-kdirt * laic)
        visd = (1 - scv) * pardir * kdirbl * np.exp(-kdirbl * laic)
        vissombra = visdf + vist - visd                   # luz das folhas à sombra
        fsombra = amax * (1 - np.exp(-vissombra * eff / max(2.0, amax)))
        vispp = (1 - scv) * pardir / sinb                 # luz direta perpendicular
        e = 1 - np.exp(-vispp * eff / max(2.0, amax))
        fsol = (amax * (1 - (amax - fsombra) * e / (eff * vispp))
                if vispp > 0 else fsombra)
        fracao_sol = np.exp(-kdirbl * laic)
        total += w * (fracao_sol * fsol + (1 - fracao_sol) * fsombra)
    return total * iaf                                    # kg CO2 ha-1 h-1
# <<< cap05_assim


# >>> cap05_totass
def fotossintese_diaria(iaf, doy, lat, rs_mj, amax=29.0, eff=0.40, kdif=0.80):
    """Fotossíntese bruta diária do dossel (kg CO2 ha-1 d-1), 3 horários de Gauss."""
    a = astro(doy, lat, rs_mj)
    if iaf <= 0 or a["dayl"] <= 0:
        return 0.0
    total = 0.0
    for x, w in zip(XG, WG):
        hora = 12 + 0.5 * a["dayl"] * x          # entre meio-dia e o pôr do sol
        sinb = max(0.0, a["sinld"] + a["cosld"] * np.cos(2 * np.pi * (hora + 12) / 24))
        par = 0.5 * rs_mj * 1e6 * sinb * (1 + 0.4 * sinb) / a["dsinbe"]   # W m-2
        pardif = min(par, sinb * a["difpp"])
        if sinb > 0:
            total += w * assim(amax, eff, iaf, kdif, sinb, par - pardif, pardif)
    return total * a["dayl"]
# <<< cap05_totass


# >>> cap05_respiracao
RM = {"folha": 0.030, "colmo": 0.015, "raiz": 0.010, "grao": 0.017}   # kg CH2O kg-1 d-1
CV = {"folha": 0.72, "colmo": 0.69, "raiz": 0.72, "grao": 0.48}       # kg MS kg-1 CH2O


def respiracao_manutencao(massas: dict, temp, q10=2.0):
    """Respiração de manutenção (kg CH2O ha-1 d-1), corrigida pela temperatura."""
    rm25 = sum(RM[o] * massas[o] for o in massas)
    return rm25 * q10 ** ((temp - 25) / 10)


def eficiencia_conversao(fracoes: dict):
    """Eficiência média de conversão de CH2O em matéria seca, dada a partição."""
    return 1 / sum(f / CV[o] for o, f in fracoes.items() if f > 0)
# <<< cap05_respiracao
