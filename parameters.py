"""Paramètres communs aux scripts et aux notebooks."""
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datas"
PARIS = ZoneInfo("Europe/Paris")
STEP = "15min"  # pas natif du marché
DAY = 96  # quarts d'heure par jour
PICASSO = pd.Timestamp("2025-04-02", tz=PARIS)  # connexion de RTE à PICASSO : début des données utilisées


def parquet(name):
    return DATA / f"{name}.parquet"
