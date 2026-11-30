"""APSIM Next Generation a partir do Python: soja com dados brasileiros (Cap. 15).

Requer o APSIM NG instalado (executável Models) e o .NET. O arquivo de simulação (.apsimx)
é um JSON: parte-se do exemplo oficial da soja e trocam-se clima, solo, data e cultivar.
"""
from __future__ import annotations

import copy
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

APSIM = Path(os.environ.get("APSIM_DIR", Path.home() / "Python" / "apsimx"))
DOTNET = Path(os.environ.get("DOTNET_ROOT", Path.home() / ".dotnet"))


# >>> cap15_met
def escreve_met(df, lat, caminho):
    """Clima diário no formato .met do APSIM (pressão de vapor em hPa)."""
    es = 6.108 * np.exp(17.27 * df.tmed / (df.tmed + 237.3))
    mensal = df.tmed.groupby(df.index.month).mean()
    cab = ["[weather.met.weather]", f"latitude = {lat:.3f} (DECIMAL DEGREES)",
           f"tav = {df.tmed.mean():.2f} (oC)",
           f"amp = {mensal.max() - mensal.min():.2f} (oC)", "",
           "year day radn maxt mint rain vp wind",
           "() () (MJ/m^2) (oC) (oC) (mm) (hPa) (m/s)"]
    tab = pd.DataFrame({"year": df.index.year, "day": df.index.dayofyear,
                        "radn": df.rs.round(2), "maxt": df.tmax.round(2),
                        "mint": df.tmin.round(2), "rain": df.pr.clip(lower=0).round(2),
                        "vp": (df.rh / 100 * es).round(2), "wind": df.u2.round(2)})
    corpo = tab.to_string(header=False, index=False)
    Path(caminho).write_text("\n".join(cab) + "\n" + corpo)
# <<< cap15_met


def _filhos(no, tipo=None, nome=None):
    for f in no.get("Children", []):
        if ((tipo is None or f.get("$type", "").startswith(tipo))
                and (nome is None or f.get("Name") == nome)):
            yield f
        yield from _filhos(f, tipo, nome)


def _um(no, tipo=None, nome=None):
    return next(_filhos(no, tipo, nome))


# >>> cap15_monta
def monta(met, solo, semeadura_ddmmm, cultivar, inicio, fim, caminho, pop=30):
    """Arquivo .apsimx com uma simulação contínua, semeando todo ano no mesmo dia.

    solo: dicionário com listas por camada (LL15, DUL, SAT, AirDry), 7 camadas.
    """
    base = json.loads((APSIM / "Examples" / "Soybean.apsimx").read_text())
    sim = _um(base, "Models.Core.Simulation")
    sim["Children"] = [f for f in sim["Children"]
                       if not f.get("$type", "").startswith("Models.Graph")]
    relogio = _um(sim, "Models.Clock")
    relogio.update({"Start": f"{inicio}T00:00:00", "End": f"{fim}T00:00:00"})
    _um(sim, "Models.Climate.Weather")["FileName"] = str(met)
    fis = _um(sim, "Models.Soils.Physical")
    solo = {**solo, "BD": [round((1 - x - 0.02) * 2.65, 2) for x in solo["SAT"]]}
    for k, v in solo.items():                      # BD coerente com a saturação
        fis[k] = [float(x) for x in v]
    _um(fis, nome="SoybeanSoil")["LL"] = [float(x) for x in solo["LL15"]]
    agua = _um(sim, "Models.Soils.Water")
    agua["InitialValues"], agua["RelativeTo"] = [float(x) for x in solo["DUL"]], "LL15"
    for m in _filhos(sim, "Models.Manager"):
        p = {d["Key"]: d for d in m.get("Parameters", [])}
        if "CultivarName" in p:                    # semeadura em data fixa
            for k, v in {"StartDate": semeadura_ddmmm, "EndDate": semeadura_ddmmm,
                         "MinESW": "-1", "MinRain": "-1", "RainDays": "1",
                         "CultivarName": cultivar, "Population": str(pop)}.items():
                p[k]["Value"] = v
    rep = _um(sim, "Models.Report")
    rep["VariableNames"] = ["[Clock].Today", "[Soybean].Grain.Total.Wt*10 as rend",
                            "[Soybean].AboveGround.Wt*10 as biomassa",
                            "[Soybean].Phenology.CurrentStageName as estadio"]
    rep["EventNames"] = ["[Soybean].Harvesting"]
    Path(caminho).write_text(json.dumps(base))
# <<< cap15_monta


# >>> cap15_roda
def roda(apsimx):
    """Executa o APSIM e lê a tabela Report do banco SQLite de saída."""
    env = dict(os.environ, DOTNET_ROOT=str(DOTNET))
    r = subprocess.run([str(DOTNET / "dotnet"), str(APSIM / "bin" / "Models.dll"),
                        str(apsimx)], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    with sqlite3.connect(Path(apsimx).with_suffix(".db")) as con:
        return pd.read_sql("select * from Report", con)
# <<< cap15_roda
