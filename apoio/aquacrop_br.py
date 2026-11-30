"""AquaCrop em Python: AquaCrop-OSPy com dados brasileiros e o executável oficial 7.3 (Cap. 12)."""
from __future__ import annotations

import numpy as np
import pandas as pd


# >>> cap12_entradas
def clima_ospy(df):
    """Série do cropbook no formato de clima do AquaCrop-OSPy."""
    nomes = {"data": "Date", "tmin": "MinTemp", "tmax": "MaxTemp",
             "pr": "Precipitation", "eto": "ReferenceET"}
    return df.reset_index().rename(columns=nomes)[list(nomes.values())[1:] + ["Date"]]


def solo_ospy(espessura_m, pmp, cc, sat, ksat=300.0, cn=72, rew=9):
    """Perfil de solo próprio (umidades em m3 m-3, Ksat em mm/d)."""
    from aquacrop import Soil
    s = Soil("custom", cn=cn, rew=rew)
    for t, w, f, x in zip(espessura_m, pmp, cc, sat):
        s.add_layer(thickness=t, thWP=w, thFC=f, thS=x, Ksat=ksat, penetrability=100)
    return s
# <<< cap12_entradas


# >>> cap12_roda
def aquacrop_safra(clima, semeadura, solo, n_camadas, cultura="Soybean",
                   irrigacao=None, inicio="09-01"):
    """Uma safra no AquaCrop-OSPy; irrigacao = limiar de umidade (% da CAD)."""
    from aquacrop import AquaCropModel, Crop, InitialWaterContent, IrrigationManagement
    ano = int(semeadura[:4])
    agua0 = InitialWaterContent(wc_type="Prop", method="Layer",  # uma por camada!
                                depth_layer=list(range(1, n_camadas + 1)),
                                value=["FC"] * n_camadas)
    irr = (IrrigationManagement(irrigation_method=1, SMT=[irrigacao] * 4)
           if irrigacao else IrrigationManagement(irrigation_method=0))
    cult = Crop(cultura, planting_date=semeadura[5:].replace("-", "/"))
    m = AquaCropModel(f"{ano}/{inicio.replace('-', '/')}", f"{ano + 1}/06/30",
                      clima_ospy(clima), solo, cult, agua0, irrigation_management=irr)
    m.run_model(till_termination=True)
    r = m.get_simulation_results().iloc[0]
    return dict(produtividade=1000 * r["Dry yield (tonne/ha)"],
                irrigacao=r["Seasonal irrigation (mm)"],
                colheita=r["Harvest Date (YYYY/MM/DD)"])
# <<< cap12_roda


def aquacrop_oficial(clima, semeadas, pmp, cc, sat, espessura_m, ksat=300.0,
                     exe=None, dados=None, cultura="SoybeanGDD"):
    """Roda o executável oficial do AquaCrop 7.3 pelo adaptador do cropemu-bench."""
    from cropemu_bench.models.aquacrop.files import AquaSoil
    from cropemu_bench.models.aquacrop.runner import AquaCrop, Season
    ac = AquaCrop(exe, dados)
    solo = AquaSoil(thickness=list(espessura_m), sat=list(100 * np.array(sat)),
                    fc=list(100 * np.array(cc)), wp=list(100 * np.array(pmp)),
                    ksat=[ksat] * len(pmp))
    w = clima.rename(columns={"pr": "rain"})[["tmin", "tmax", "rain", "eto"]]
    temp = [Season(weather=w, soil=solo, crop=ac.crop(cultura), sowing=pd.Timestamp(s),
                   start=pd.Timestamp(s) - pd.Timedelta(days=45),
                   end=pd.Timestamp(s) + pd.Timedelta(days=200), initial_water=1.0)
            for s in semeadas]
    return ac.simulate(temp, n_jobs=4).summary
