"""Carbono e nitrogênio no sistema solo-planta (Cap. 8)."""
from __future__ import annotations

import numpy as np


# >>> cap08_fatores
def f_temperatura(t, q10=2.0, tref=25.0):
    """Fator de temperatura da decomposição (Q10)."""
    return q10 ** ((np.asarray(t) - tref) / 10)


def f_umidade(fracao_disponivel):
    """Fator de umidade: cresce linearmente até a metade da água disponível."""
    return np.clip(0.1 + 0.9 * np.asarray(fracao_disponivel) / 0.5, 0.1, 1.0)
# <<< cap08_fatores


# >>> cap08_icbm
def icbm(anos, entrada, y0, o0, k1=0.8, k2=0.015, h=0.13, r=1.0):
    """Modelo ICBM de dois compartimentos (Andrén e Kätterer, 1997), passo anual.

    dY/dt = i - k1 r Y   (jovem);  dO/dt = h k1 r Y - k2 r O   (estável).
    entrada: t C ha-1 ano-1; Y, O: t C ha-1; r: fator de clima (temperatura e umidade).
    """
    y, o = [y0], [o0]
    for _ in range(anos):
        dy = entrada - k1 * r * y[-1]
        do = h * k1 * r * y[-1] - k2 * r * o[-1]
        y.append(y[-1] + dy)
        o.append(o[-1] + do)
    return np.array(y), np.array(o)
# <<< cap08_icbm


# >>> cap08_diluicao
def n_critico(biomassa_t, a=3.40, b=0.37):
    """N crítico (%) do milho (Plénet e Lemaire, 1999); biomassa em t/ha."""
    w = np.maximum(np.asarray(biomassa_t, dtype=float), 1.0)  # fixo abaixo de 1 t/ha
    return a * w ** (-b)
# <<< cap08_diluicao


# >>> cap08_milho
def milho_n(clima, solo_agua, adubo, c_solo=63.0, k_humus=0.015, cn_humus=11.0,
            rue=3.4, tb=8.0, tt_pico=850.0, tt_mat=1600.0, iaf_max=5.0):
    """Milho pela RUE (g por MJ de PAR) com N do solo: mineralização, adubo,
    lixiviação com a drenagem e absorção limitada pela oferta. adubo: {dia: kg N/ha}."""
    nmin, n_planta, w, tt, saida = 20.0, 0.0, 0.0, 0.0, []
    mineraliza = c_solo * 1000 * k_humus / cn_humus / 365      # kg N ha-1 d-1 a 25 °C
    for dia, (data, d) in enumerate(clima.iterrows()):
        tt += max(0.0, d.tmed - tb)
        x = tt / tt_pico
        iaf = iaf_max * x * np.exp(1 - x)
        agua = solo_agua.passo(d.pr, d.eto, iaf, min(1200.0, 50 + 15 * dia))
        disp = 1 - agua["esgot"]
        miner = mineraliza * f_temperatura(d.tmed) * f_umidade(disp)
        nmin += adubo.get(dia, 0.0) + miner
        lixivia = nmin * min(1.0, agua["drenagem"] / 300.0)  # 300 mm de água no perfil
        nmin -= lixivia
        nc = n_critico(w / 1000) / 100                         # fração (w em kg/ha)
        inni = min(1.0, n_planta / (nc * w)) if w > 1000 else 1.0
        dw = rue * 0.48 * d.rs * (1 - np.exp(-0.4 * iaf)) * 10 * agua["swfac"] * inni
        demanda = max(0.0, nc * (w + dw) - n_planta)
        absorve = min(demanda, 0.2 * nmin)              # até 20% do N mineral por dia
        nmin -= absorve
        n_planta += absorve
        w += dw
        saida.append(dict(data=data, w=w, n_planta=n_planta, nmin=nmin, inni=inni,
                          lixivia=lixivia, swfac=agua["swfac"]))
        if tt >= tt_mat:
            break
    return saida
# <<< cap08_milho
