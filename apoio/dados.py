"""Acesso local aos dados brutos e processados deste repositório."""
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "dados" / "raw"
PROCESSED = RAIZ / "dados" / "processed"

LOCAIS = {
    "santahelena": ("Santa Helena", "PR", -24.860, -54.333, 260),
    "cascavel": ("Cascavel", "PR", -24.956, -53.455, 780),
    "londrina": ("Londrina", "PR", -23.310, -51.163, 585),
    "passofundo": ("Passo Fundo", "RS", -28.263, -52.407, 687),
    "dourados": ("Dourados", "MS", -22.221, -54.806, 430),
    "rioverde": ("Rio Verde", "GO", -17.792, -50.920, 750),
    "sorriso": ("Sorriso", "MT", -12.546, -55.711, 365),
    "petrolina": ("Petrolina", "PE", -9.389, -40.502, 380),
    "saojoaquim": ("São Joaquim", "SC", -28.294, -49.932, 1350),
}

def clima(local: str, inicio=None, fim=None):
    """Lê o CSV climático bruto e retorna um DataFrame indexado por data."""
    df = pd.read_csv(RAW / "xavier" / f"{local}.csv", index_col="data", parse_dates=["data"])
    if inicio is not None or fim is not None:
        df = df.loc[inicio:fim]
    df = df.dropna(subset=["tmax", "tmin", "rs"]).copy()
    df["tmed"] = (df["tmax"] + df["tmin"]) / 2
    return df

def _arquivo(rel: str) -> Path:
    rel = str(rel).removeprefix("dados/")
    if rel.startswith("cache/"):
        rel = rel.removeprefix("cache/")
        candidatos = [PROCESSED / rel]
    else:
        candidatos = [RAW / rel, PROCESSED / rel]
    for caminho in candidatos:
        if caminho.is_file():
            return caminho
    raise FileNotFoundError(f"Arquivo não encontrado nos dados do repositório: {rel}")

def em_cache(nome: str, funcao=None, *args, **kwargs):
    """Abre um CSV já versionado em dados/processed; nunca baixa dados."""
    df = pd.read_csv(_arquivo(f"cache/{nome}.csv"), index_col=0)
    if len(df.index) and isinstance(df.index[0], str) and len(df.index[0]) >= 10 and df.index[0][4:5] == "-":
        try:
            df.index = pd.to_datetime(df.index, format="ISO8601")
        except (ValueError, TypeError):
            pass
    return df
