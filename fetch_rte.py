"""Collecte des API RTE dans datas/ : seuls les jours manquants sont téléchargés.

    python fetch_rte.py [ressource ...]
"""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from dotenv import load_dotenv
from tqdm import tqdm

from parameters import DATA, PARIS, ROOT, parquet

load_dotenv(ROOT / ".env")

TOKEN_URL = "https://digital.iservices.rte-france.com/token/oauth/"
BASE = "https://digital.iservices.rte-france.com/open_api"
ENERGY = f"{BASE}/balancing_energy/v5"
CAPACITY = f"{BASE}/balancing_capacity/v6"  # le Swagger indique /v5 à tort

RAW_DIR = DATA / "raw"

ENERGY_START = date(2023, 11, 21)  # activation aFRR par préséance économique
CAPACITY_START = date(2024, 6, 1)  # réouverture de l'appel d'offres de capacité aFRR


@dataclass(frozen=True)
class Resource:
    name: str
    url: str
    since: date = CAPACITY_START
    keep: tuple = ()  # (colonne, valeurs gardées) : filtre appliqué à la collecte


RESOURCES = {r.name: r for r in [
    Resource("afrr_marginal_price", f"{ENERGY}/afrr_marginal_price", since=ENERGY_START),
    Resource("capacite_prix", f"{CAPACITY}/result_procured_reserves", keep=("reserve", ("AFRR",))),
    Resource("capacite_volume", f"{CAPACITY}/tso_need_for_procured_reserves", keep=("reserve", ("aFRR",))),
    Resource("offres_afrr", f"{CAPACITY}/aggregatedoffers_afrr_energybids"),
    Resource("prevision_eolien_solaire", f"{BASE}/generation_forecast/v3/forecasts", keep=("type", ("D-1",))),
    Resource("consommation", f"{BASE}/consumption/v1/short_term", keep=("type", ("REALISED", "D-2"))),
]}


class TokenManager:
    def __init__(self, client_id: str | None, client_secret: str | None):
        if not client_id or not client_secret:
            raise SystemExit("RTE_CLIENT_ID / RTE_CLIENT_SECRET manquants (voir .env.example)")
        self._creds = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
        self._token, self._expires_at = None, 0.0
        self._lock = threading.Lock()

    def get(self, force: bool = False) -> str:
        with self._lock:
            if force or not self._token or time.time() > self._expires_at:
                r = requests.post(TOKEN_URL, headers={"Authorization": f"Basic {self._creds}"}, timeout=30)
                r.raise_for_status()
                js = r.json()
                self._token = js["access_token"]
                self._expires_at = time.time() + int(js.get("expires_in", 7200)) - 120  # marge de 2 min
            return self._token


def fmt_date(dt: datetime) -> str:
    dt = dt.astimezone(PARIS) if dt.tzinfo else dt.replace(tzinfo=PARIS)
    return dt.isoformat(timespec="seconds")


def fetch(res: Resource, tokens: TokenManager, start: datetime, end: datetime, max_retries: int = 4):
    """GET avec reprise : 401 renouvelle le token, 429/5xx attente exponentielle ; None si 204."""
    params, renew = {"start_date": fmt_date(start), "end_date": fmt_date(end)}, False
    for attempt in range(max_retries):
        try:
            r = requests.get(res.url, params=params, timeout=90,
                             headers={"Authorization": f"Bearer {tokens.get(force=renew)}"})
        except requests.RequestException:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        renew = r.status_code == 401
        if r.status_code == 204:
            return None
        if r.status_code in (401, 429) or r.status_code >= 500:
            if attempt < max_retries - 1:
                time.sleep(0 if r.status_code == 401 else 2 ** attempt)
                continue
        if r.status_code >= 400:
            try:
                err = r.json().get("error_description") or r.json()
            except ValueError:
                err = r.text[:200]
            raise RuntimeError(f"{r.status_code}: {err}")
        return r.json()


def day_chunks(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    out, cur = [], start
    while cur + timedelta(days=1) <= end:
        out.append((cur, cur + timedelta(days=1)))
        cur += timedelta(days=1)
    return out


def flatten(obj, parent: dict | None = None) -> list[dict]:
    """JSON imbriqué -> lignes, les champs des parents recopiés sur chaque ligne enfant."""
    parent = parent or {}
    if isinstance(obj, list):
        rows = [r for item in obj for r in flatten(item, parent)]
        return rows or [dict(parent)]
    if not isinstance(obj, dict):
        return [{**parent, "value": obj}]

    scalars, lists = {}, {}
    for k, v in obj.items():
        if isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v):
            lists[k] = v
        elif isinstance(v, dict):
            sub = flatten(v)
            if len(sub) == 1:
                scalars.update({f"{k}_{sk}": sv for sk, sv in sub[0].items()})
            else:
                lists[k] = [v]
        elif isinstance(v, list):
            scalars[k] = ",".join(map(str, v))
        else:
            scalars[k] = v

    row = {(f"parent_{k}" if k in scalars else k): v for k, v in parent.items()}
    row.update(scalars)
    if not lists:
        return [row]
    rows = []
    for k, v in lists.items():
        tag = {"_list": k} if len(lists) > 1 else {}
        rows += [{**r, **tag} for r in flatten(v, row)]
    return rows


def to_frame(payload, res: Resource) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    if res.name == "afrr_marginal_price":
        return parse_marginal(payload)
    body = payload.get(res.name, payload) if isinstance(payload, dict) else payload
    df = pd.DataFrame(flatten(body))
    if res.keep and res.keep[0] in df:
        df = df[df[res.keep[0]].isin(res.keep[1])]
    for c in df.columns:
        if df[c].dtype == object:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() == df[c].notna().sum() and df[c].notna().any():
                df[c] = num
    return df


MARGINAL_NUM = {"up_marginal_price": "upward_afrr_marginal_price",
                "down_marginal_price": "downward_afrr_marginal_price",
                "pdemand": "pdemand",
                "afrr_for_france": "afrr_for_france",
                "afrr_in_france": "afrr_in_france"}
MARGINAL_BOOL = ["prorata_mode", "picasso_connection"]


def _num(x):
    if x in (None, "Invalid", "", "NaN"):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_marginal(payload) -> pd.DataFrame:
    """Prix marginaux : une ligne par pas de 4 s, en heure de Paris."""
    blocks = payload if isinstance(payload, list) else payload.get("afrr_marginal_price", [payload])
    rows = [{"start": f"{str(day['start_date'])[:10]}T{d['step']}",
             **{out: _num(d.get(src)) for out, src in MARGINAL_NUM.items()},
             **{c: str(d.get(c)).lower() == "true" for c in MARGINAL_BOOL}}
            for block in blocks
            for day in block.get("days", [])
            for d in day.get("datas", [])]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["start"] = pd.to_datetime(df["start"])
    df = df.sort_values("start", kind="stable").reset_index(drop=True)
    try:  # heures en double au passage à l'heure d'hiver
        df["start"] = df["start"].dt.tz_localize(PARIS, ambiguous="infer", nonexistent="shift_forward")
    except Exception:
        df["start"] = df["start"].dt.tz_localize(PARIS, ambiguous=True, nonexistent="shift_forward")
    df[list(MARGINAL_NUM)] = df[list(MARGINAL_NUM)].astype("float64")
    df[MARGINAL_BOOL] = df[MARGINAL_BOOL].astype("bool")
    return df


def fetch_frame(res: Resource, tokens: TokenManager, start: datetime, end: datetime) -> pd.DataFrame:
    """Une journée ; en deux moitiés si l'API refuse la période (jour de 25 h)."""
    try:
        return to_frame(fetch(res, tokens, start, end), res)
    except RuntimeError as err:
        if "long period" not in str(err):
            raise
        mid = start + (end - start) / 2
        return pd.concat([to_frame(fetch(res, tokens, a, b), res) for a, b in ((start, mid), (mid, end))],
                         ignore_index=True)


def download(res: Resource, tokens: TokenManager, start: datetime, end: datetime, workers: int = 2) -> int:
    """Un fichier par jour dans datas/raw/<ressource>/ (cache de reprise) ; renvoie le nombre de jours en échec."""
    d = RAW_DIR / res.name
    d.mkdir(parents=True, exist_ok=True)
    todo = [(s, e) for s, e in day_chunks(start, end) if not (d / f"{s.date()}.parquet").exists()]
    if not todo:
        return 0
    ko, batch = 0, workers * 4  # lots bornés pour libérer la mémoire au fil de l'eau
    with ThreadPoolExecutor(max_workers=workers) as ex, tqdm(total=len(todo), desc=res.name, leave=False) as bar:
        for i in range(0, len(todo), batch):
            futs = {ex.submit(fetch_frame, res, tokens, s, e): s.date() for s, e in todo[i:i + batch]}
            for fut in as_completed(futs):
                day = futs.pop(fut)
                try:
                    df = fut.result()
                except Exception as err:
                    ko += 1
                    tqdm.write(f"  {res.name} {day} KO: {err}")
                    continue
                finally:
                    bar.update(1)
                if len(df):
                    df.to_parquet(d / f"{day}.parquet", index=False)
                del fut, df
    return ko


def merge(res: Resource) -> int:
    """Fichiers journaliers -> datas/<ressource>.parquet."""
    files = sorted((RAW_DIR / res.name).glob("*.parquet"))
    if not files:
        return 0
    schema = pa.unify_schemas([pq.read_schema(f) for f in files], promote_options="permissive")
    n, out = 0, parquet(res.name)
    tmp = out.with_suffix(".tmp")  # écriture atomique
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=9) as w:
        for f in files:
            t = pq.read_table(f)
            cols = [t.column(c).cast(schema.field(c).type) if c in t.column_names
                    else pa.nulls(t.num_rows, schema.field(c).type) for c in schema.names]
            w.write_table(pa.Table.from_arrays(cols, schema=schema))
            n += t.num_rows
    tmp.replace(out)
    return n


def main():
    names = sys.argv[1:] or list(RESOURCES)
    if unknown := set(names) - set(RESOURCES):
        raise SystemExit(f"Ressources inconnues : {', '.join(sorted(unknown))}. Disponibles : {', '.join(RESOURCES)}")
    end = datetime.now(PARIS).replace(hour=0, minute=0, second=0, microsecond=0)
    tokens = TokenManager(os.getenv("RTE_CLIENT_ID"), os.getenv("RTE_CLIENT_SECRET"))
    for name in names:
        res = RESOURCES[name]
        ko = download(res, tokens, datetime.combine(res.since, datetime.min.time(), PARIS), end, workers=3)
        print(f"{name:40s} {merge(res):>10} lignes" + (f"  ({ko} jours KO)" if ko else ""))


if __name__ == "__main__":
    main()
