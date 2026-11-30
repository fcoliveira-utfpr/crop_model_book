"""Estrutura de modelos dinâmicos e integradores numéricos (Cap. 2)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# >>> cap02_integradores
def passo_euler(f, x, t, dt):
    """Um passo de Euler: x(t + dt) = x(t) + dt * f(x, t)."""
    return x + dt * f(x, t)


def passo_rk4(f, x, t, dt):
    """Um passo de Runge-Kutta de 4.ª ordem."""
    k1 = f(x, t)
    k2 = f(x + dt / 2 * k1, t + dt / 2)
    k3 = f(x + dt / 2 * k2, t + dt / 2)
    k4 = f(x + dt * k3, t + dt)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrar(f, x0, t0, t1, dt, metodo=passo_rk4):
    """Integra dx/dt = f(x, t) de t0 a t1 com passo fixo; retorna tempos e estados."""
    ts = np.arange(t0, t1 + dt / 2, dt)
    xs = [np.asarray(x0, dtype=float)]
    for t in ts[:-1]:
        xs.append(metodo(f, xs[-1], t, dt))
    return ts, np.array(xs)
# <<< cap02_integradores


# >>> cap02_classe
class Modelo:
    """Modelo dinâmico com passo diário: estado, parâmetros, forçantes e saídas."""

    estado_inicial: dict = {}
    parametros: dict = {}

    def __init__(self, **parametros):
        self.p = {**self.parametros, **parametros}     # padrão + alterações
        self.s = dict(self.estado_inicial)

    def taxas(self, s, d):
        """Calcula as taxas a partir do estado s e das forçantes do dia d."""
        raise NotImplementedError

    def fim(self, s):
        return False

    def integrar(self, forcantes: pd.DataFrame) -> pd.DataFrame:
        saida = []
        for data, d in forcantes.iterrows():
            r = self.taxas(self.s, d)                    # 1) todas as taxas
            for nome, taxa in r.items():                 # 2) depois os estados
                self.s[nome] += taxa
            saida.append({"data": data, **self.s})
            if self.fim(self.s):
                break
        return pd.DataFrame(saida).set_index("data")
# <<< cap02_classe


# >>> cap02_balde
class Balde(Modelo):
    """Água no solo em uma camada (mm), com chuva, evapotranspiração e drenagem."""

    estado_inicial = {"agua": 100.0, "chuva": 0.0, "et": 0.0, "drenagem": 0.0}
    parametros = {"cc": 120.0, "pmp": 40.0, "kd": 0.5}

    def taxas(self, s, d):
        p = self.p
        fracao = (s["agua"] - p["pmp"]) / (p["cc"] - p["pmp"])  # água disponível
        et = d.eto * min(1.0, max(0.0, fracao) / 0.5)           # reduz abaixo de 50%
        excesso = max(0.0, s["agua"] + d.pr - et - p["cc"])
        dren = p["kd"] * excesso                     # drena parte do excesso
        return {"agua": d.pr - et - dren, "chuva": d.pr, "et": et,
                "drenagem": dren}
# <<< cap02_balde


# >>> cap02_vetorizado
def soja_rue_vetor(tmed, rs, rue=1.3, k=0.5, iaf_max=5.0, tt_pico=1000.0,
                   tt_maturacao=1900.0, tb=10.0, ic=0.40):
    """Mesmo modelo do Cap. 1 para muitas safras ao mesmo tempo.

    tmed, rs: matrizes (safras × dias). Retorna a produtividade (kg/ha) de cada safra.
    """
    tt = np.cumsum(np.maximum(0.0, tmed - tb), axis=1)
    ativo = (tt - np.maximum(0.0, tmed - tb)) < tt_maturacao   # dias até a maturação
    x = tt / tt_pico
    fi = 1 - np.exp(-k * iaf_max * x * np.exp(1 - x))
    biomassa = np.sum(rue * fi * 0.48 * rs * ativo, axis=1)
    return ic * biomassa * 10
# <<< cap02_vetorizado
