"""Água no solo: retenção, balanço em camadas, evaporação, transpiração e estresse (Cap. 7)."""
from __future__ import annotations

import numpy as np


# >>> cap07_saxton
def saxton_rawls(areia, argila, mo):
    """Umidades (m3 m-3) no ponto de murcha, na capacidade de campo e na saturação.

    Saxton e Rawls (2006); areia e argila em fração (0-1), matéria orgânica em %.
    """
    S, C, M = areia, argila, mo
    t1500t = -0.024 * S + 0.487 * C + 0.006 * M + 0.005 * S * M - 0.013 * C * M \
        + 0.068 * S * C + 0.031
    pmp = t1500t + (0.14 * t1500t - 0.02)
    t33t = -0.251 * S + 0.195 * C + 0.011 * M + 0.006 * S * M - 0.027 * C * M \
        + 0.452 * S * C + 0.299
    cc = t33t + (1.283 * t33t ** 2 - 0.374 * t33t - 0.015)
    ts33t = 0.278 * S + 0.034 * C + 0.022 * M - 0.018 * S * M - 0.027 * C * M \
        - 0.584 * S * C + 0.078
    ts33 = ts33t + (0.636 * ts33t - 0.107)
    sat = cc + ts33 - 0.097 * S + 0.043
    return pmp, cc, sat
# <<< cap07_saxton


def van_genuchten(h, theta_r, theta_s, alfa, n):
    """Umidade em função do potencial matricial h (cm, positivo para sucção)."""
    m = 1 - 1 / n
    return theta_r + (theta_s - theta_r) / (1 + (alfa * np.abs(h)) ** n) ** m


# >>> cap07_cn
def escoamento_cn(chuva, cn):
    """Escoamento superficial (mm) pelo método da curva-número."""
    s = 25400 / cn - 254                       # retenção potencial (mm)
    return (chuva - 0.2 * s) ** 2 / (chuva + 0.8 * s) if chuva > 0.2 * s else 0.0
# <<< cap07_cn


# >>> cap07_balanco_a
class SoloCamadas:
    """Balanço de água em camadas (tipo DSSAT): infiltração, drenagem, evaporação e
    absorção pelas raízes. Umidades em m3 m-3, espessuras e água em mm."""

    def __init__(self, espessura, pmp, cc, sat, swcon=0.5, cn=75, u=6.0,
                 kl=0.07, rwuep1=1.5, inicial=1.0):
        self.e = np.asarray(espessura, float)
        self.pmp, self.cc, self.sat = (np.asarray(x, float) for x in (pmp, cc, sat))
        self.swcon, self.cn, self.u, self.kl, self.rwuep1 = swcon, cn, u, kl, rwuep1
        self.agua = (self.pmp + inicial * (self.cc - self.pmp)) * self.e   # mm
        self.soma_es, self.t2 = 0.0, 0.0      # evaporação acumulada; dias no 2.º est.
        self.topo = np.concatenate([[0], np.cumsum(self.e)[:-1]])

    def infiltra_e_drena(self, chuva):
        runoff = escoamento_cn(chuva, self.cn)
        entra = chuva - runoff
        for i in range(len(self.e)):          # enche até a saturação, o resto desce
            cabe = self.sat[i] * self.e[i] - self.agua[i]
            dentro = min(entra, cabe)
            self.agua[i] += dentro
            entra -= dentro
        dren = 0.0
        for i in range(len(self.e)):          # drena SWCON do excesso sobre a CC
            exc = max(0.0, self.agua[i] - self.cc[i] * self.e[i]) * self.swcon
            self.agua[i] -= exc
            if i + 1 < len(self.e):
                self.agua[i + 1] += exc
            else:
                dren = exc
        return runoff, dren
# <<< cap07_balanco_a

    # >>> cap07_balanco_b
    def evapora(self, es_pot, chuva):
        """Evaporação do solo em dois estágios (Ritchie, 1972), na camada superficial."""
        if chuva > es_pot:                    # chuva reinicia o 1.º estágio
            self.soma_es, self.t2 = 0.0, 0.0
        if self.soma_es < self.u:             # 1.º estágio: limitada pela energia
            es = es_pot
        else:                                 # 2.º estágio: limitada pelo solo
            self.t2 += 1
            es = min(es_pot, 3.5 * (np.sqrt(self.t2) - np.sqrt(self.t2 - 1)))
        es = min(es, self.agua[0] - 0.5 * self.pmp[0] * self.e[0])
        self.agua[0] -= max(es, 0.0)
        self.soma_es += max(es, 0.0)
        return max(es, 0.0)

    def absorve(self, ep, prof_raiz):
        """Absorção pelas raízes: até kl da água disponível de cada camada com raiz."""
        fr = np.clip((prof_raiz - self.topo) / self.e, 0, 1)      # fração com raiz
        disp = np.maximum(0, self.agua - self.pmp * self.e) * fr
        trwu = self.kl * disp.sum()                               # capacidade (mm)
        tr = min(ep, trwu)
        if trwu > 0:
            self.agua -= tr * self.kl * disp / trwu
        swfac = min(1.0, trwu / ep) if ep > 0 else 1.0            # fotossíntese
        turfac = min(1.0, trwu / (self.rwuep1 * ep)) if ep > 0 else 1.0  # expansão
        return tr, swfac, turfac

    # <<< cap07_balanco_b

    # >>> cap07_balanco_c
    def fracao_esgotada(self, prof_raiz):
        """Fração da água disponível já consumida na zona das raízes."""
        fr = np.clip((prof_raiz - self.topo) / self.e, 0, 1)
        cad = ((self.cc - self.pmp) * self.e * fr).sum()
        disp = (np.clip(self.agua - self.pmp * self.e, 0, None) * fr).sum()
        return 1 - min(1.0, disp / cad) if cad > 0 else 0.0

    def passo(self, chuva, eto, iaf, prof_raiz, kc=1.1, k=0.5):
        runoff, dren = self.infiltra_e_drena(chuva)
        cob = 1 - np.exp(-k * iaf)
        es = self.evapora(eto * (1 - cob), chuva)
        tr, swfac, turfac = self.absorve(eto * kc * cob, prof_raiz)
        return dict(runoff=runoff, drenagem=dren, es=es, tr=tr, ep=eto * kc * cob,
                    swfac=swfac, turfac=turfac, agua=self.agua.sum(),
                    esgot=self.fracao_esgotada(prof_raiz))
    # <<< cap07_balanco_c


# >>> cap07_ks
def ks_fao56(fracao_esgotada, p=0.5):
    """Coeficiente de estresse da FAO-56: 1 até esgotar p da água disponível."""
    return np.clip((1 - fracao_esgotada) / (1 - p), 0, 1)


def ks_aquacrop(fracao_esgotada, p_sup=0.5, p_inf=0.95, forma=3.0):
    """Coeficiente de estresse do AquaCrop: curva convexa entre p_sup e p_inf."""
    x = np.clip((np.asarray(fracao_esgotada) - p_sup) / (p_inf - p_sup), 0, 1)
    return 1 - (np.exp(x * forma) - 1) / (np.exp(forma) - 1)


def ky_doorenbos(etr, etm, ky):
    """Ya/Ym pelo produtório das fases, com 1 - Ya/Ym = ky (1 - ETr/ETm)."""
    r = [max(0.0, 1 - k * (1 - a / m)) for a, m, k in zip(etr, etm, ky)]
    return float(np.prod(r))
# <<< cap07_ks
