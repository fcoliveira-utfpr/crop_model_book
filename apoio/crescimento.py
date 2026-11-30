"""Crescimento, partição, área foliar e formação da produtividade da soja (Cap. 6).

Modelo do tipo SUCROS/WOFOST: fotossíntese do dossel (Cap. 5), respiração, partição por
estádio (tabelas do WOFOST para a soja), área foliar por classes de idade, número de grãos
definido pela taxa de crescimento entre R1 e R5 e enchimento limitado pela demanda dos grãos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dossel import eficiencia_conversao, fotossintese_diaria, respiracao_manutencao
from .estresses import efeito_co2, fator_calor

# >>> cap06_tabelas
# Tabelas do WOFOST 7.2 para a soja: (DVS, fração)
FRTB = [(0.0, 0.65), (0.75, 0.35), (1.0, 0.15), (1.5, 0.0), (2.0, 0.0)]   # raízes
FLTB = [(0.0, 0.70), (1.0, 0.70), (1.15, 0.60), (1.3, 0.43), (1.5, 0.15), (2.0, 0.0)]
FSTB = [(0.0, 0.30), (1.0, 0.30), (1.15, 0.25), (1.3, 0.10), (1.5, 0.10), (2.0, 0.0)]
FOTB = [(0.0, 0.00), (1.0, 0.00), (1.15, 0.15), (1.3, 0.47), (1.5, 0.75), (2.0, 1.0)]
SLATB = [(0.0, 0.0014), (0.45, 0.0025), (0.9, 0.0025), (2.0, 0.0007)]       # ha kg-1


def tab(t, x):
    """Interpolação linear numa tabela [(x, y), ...], como AFGEN do WOFOST."""
    xs, ys = zip(*t)
    return float(np.interp(x, xs, ys))
# <<< cap06_tabelas


PADRAO = dict(amax=40.0, eff=0.40, kdif=0.80, span=32.0, tbase=7.0, rgrlai=0.01,
              tdwi=120.0, laiem=0.05, esc_sla=0.7, graos_por_cgr=150.0, peso_grao_max=0.21,
              dur_enchimento=23.0, remob=0.04, prof_max=1200.0, taxa_raiz=20.0,
              co2=400.0, t_crit=None)


# >>> cap06_modelo_a
def soja_sucros(clima, lat, dvs, sombra=None, solo=None, **p):
    """Simula a soja dia a dia; dvs é a série diária do estádio (dvs_soja).

    Com solo=SoloCamadas(...), a água limita a fotossíntese e a expansão foliar.
    """
    p = {**PADRAO, **p}
    w0 = p["tdwi"]
    m = dict(folha=0.35 * w0, colmo=0.15 * w0, raiz=0.5 * w0, grao=0.0)  # kg ha-1
    folhas = [[p["laiem"] / tab(SLATB, 0), 0.0, tab(SLATB, 0)]]  # massa, idade, SLA
    cgr_r1r5, n_graos, morta, raiz, saida = [], 0.0, 0.0, 50.0, []
    f_fot, f_cond = efeito_co2(p["co2"])                          # Cap. 9
    calor = []
    for data, d in clima.loc[dvs.index].iterrows():
        s = dvs[data]
        iaf = sum(w * sla for w, _, sla in folhas)
        rs = d.rs * (sombra(s) if sombra else 1.0)
        bruta = fotossintese_diaria(iaf, data.dayofyear, lat, rs, p["amax"],
                                    p["eff"], p["kdif"]) * 30 / 44 * f_fot
        agua = dict(swfac=1.0, turfac=1.0)
        if solo is not None:                                        # Cap. 7
            if s < 1.3:
                raiz = min(p["prof_max"], raiz + p["taxa_raiz"])
            agua = solo.passo(d.pr, d.eto, iaf, raiz, kc=1.1 * f_cond)
            bruta *= agua["swfac"]
        rm = min(respiracao_manutencao(m, d.tmed), bruta)
        fr = tab(FRTB, s)
        part = dict(raiz=fr, folha=(1 - fr) * tab(FLTB, s),
                    colmo=(1 - fr) * tab(FSTB, s), grao=(1 - fr) * tab(FOTB, s))
        cresc = (bruta - rm) * eficiencia_conversao(part)           # kg MS ha-1
        # <<< cap06_modelo_a
        # >>> cap06_modelo_b
        if 1.0 <= s < 1.3:                                          # R1 a R5
            cgr_r1r5.append(cresc / 10)                             # g m-2 d-1
            calor.append(fator_calor(d.tmax, p["t_crit"]) if p["t_crit"] else 1.0)
        if s >= 1.3 and n_graos == 0 and cgr_r1r5:                  # fixa os grãos
            n_graos = p["graos_por_cgr"] * np.mean(cgr_r1r5) * np.mean(calor)
        teto = n_graos * p["peso_grao_max"] * 10                    # kg ha-1
        taxa = teto / p["dur_enchimento"]
        demanda = min(taxa, teto - m["grao"])
        oferta = part["grao"] * cresc + p["remob"] * m["colmo"] * (s >= 1.3)
        ganho = min(oferta, demanda) if n_graos > 0 else 0.0
        m["colmo"] += part["colmo"] * cresc + part["grao"] * cresc - ganho
        m["grao"] += ganho
        m["raiz"] += part["raiz"] * cresc
        m["folha"] += part["folha"] * cresc
        sla = p["esc_sla"] * tab(SLATB, s) * agua["turfac"]          # expansão
        folhas.append([part["folha"] * cresc, 0.0, sla])
        for f in folhas:                                            # envelhecimento
            f[1] += max(0.0, d.tmed - p["tbase"]) / (35 - p["tbase"])
        mortas = sum(f[0] for f in folhas if f[1] > p["span"])
        folhas = [f for f in folhas if f[1] <= p["span"]]
        m["folha"] -= mortas
        morta += mortas
        saida.append(dict(data=data, dvs=s, iaf=iaf, bruta=bruta, rm=rm, cresc=cresc,
                          n_graos=n_graos, folha_morta=morta, **m,
                          **{k: v for k, v in agua.items() if k != "agua"}))
    return pd.DataFrame(saida).set_index("data")
# <<< cap06_modelo_b
