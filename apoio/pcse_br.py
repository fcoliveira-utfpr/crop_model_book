"""WOFOST e LINTUL pelo PCSE com dados brasileiros (Cap. 13)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .dados import RAIZ

# >>> cap13_clima
from pcse.base import WeatherDataContainer, WeatherDataProvider
from pcse.util import reference_ET


class ClimaXavier(WeatherDataProvider):
    """Provedor de clima do PCSE a partir de uma série diária deste repositório."""

    def __init__(self, df, lat, lon, alt, angst=(0.25, 0.50)):
        super().__init__()
        self.latitude, self.longitude, self.elevation = lat, lon, alt
        self.angstA, self.angstB = angst
        for data, r in df.iterrows():
            es = 0.6108 * np.exp(17.27 * r.tmed / (r.tmed + 237.3))       # kPa
            vap = 10 * es * r.rh / 100                                     # hPa
            dia = data.date()
            e0, es0, et0 = reference_ET(dia, lat, alt, r.tmin, r.tmax, r.rs * 1e6,
                                        vap, r.u2, *angst)
            self._store_WeatherDataContainer(WeatherDataContainer(
                LAT=lat, LON=lon, ELEV=alt, DAY=dia, IRRAD=r.rs * 1e6,
                TMIN=r.tmin, TMAX=r.tmax, VAP=vap, RAIN=r.pr / 10, WIND=r.u2,
                E0=e0 / 10, ES0=es0 / 10, ET0=et0 / 10), dia)              # cm d-1
# <<< cap13_clima


# >>> cap13_agro
def agromanejo(cultura, variedade, semeadura, colheita_max=180):
    s = pd.Timestamp(semeadura).date()
    return [{s - dt.timedelta(days=10): {"CropCalendar": {
        "crop_name": cultura, "variety_name": variedade,
        "crop_start_date": s, "crop_start_type": "sowing",
        "crop_end_date": s + dt.timedelta(days=colheita_max),
        "crop_end_type": "maturity", "max_duration": colheita_max},
        "TimedEvents": None, "StateEvents": None}}]


SOLO = dict(SMFCF=0.42, SMW=0.29, SM0=0.50, CRAIRC=0.06, RDMSOL=120.0, SOPE=10.0,
            KSUB=10.0, K0=10.0)                               # Latossolo argiloso
# <<< cap13_agro


# >>> cap13_roda
def wofost(clima_pcse, semeadura, modelo="Wofost72_WLP_CWB", cultura="maize",
           variedade="Grain_maize_201", **mudancas):
    """Roda o WOFOST do PCSE; mudancas altera parâmetros (ex.: TSUM1=900)."""
    import pcse.models
    from pcse.base import ParameterProvider
    from pcse.input import WOFOST72SiteDataProvider, YAMLCropDataProvider
    pasta = str(RAIZ / "dados" / "raw" / "wofost")                # WAV abaixo: em cm!
    cult = YAMLCropDataProvider(fpath=pasta, force_reload=True)
    cult.set_active_crop(cultura, variedade)
    sitio = WOFOST72SiteDataProvider(WAV=10.0, SMLIM=0.42)
    p = ParameterProvider(cropdata=cult, soildata=SOLO, sitedata=sitio)
    for k, v in mudancas.items():
        p.set_override(k, v, check=False)
    agro = agromanejo(cultura, variedade, semeadura)
    m = getattr(pcse.models, modelo)(p, clima_pcse, agro)
    m.run_till_terminate()
    return pd.DataFrame(m.get_output()).set_index("day"), m.get_summary_output()[0]
# <<< cap13_roda
