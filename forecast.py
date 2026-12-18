"""Prévision du lendemain au 1/4 h des prix aFRR avec TS-ICL v2.

    python forecast.py --target cap_up [--days 30] [--end 2026-11-23]   # backtest
    python forecast.py --predict --target cap_up                          # prévision du lendemain
    python forecast.py --report                                           # figures du README
"""

import argparse

import numpy as np
import pandas as pd
from tsicl import TSICL

from parameters import DATA, PARIS, PICASSO, ROOT, STEP, parquet

MODEL = ROOT / "models" / "tsicl-v2.ckpt"  # téléchargé depuis Hugging Face au premier lancement
NAMES = {"up": "Activation hausse", "down": "Activation baisse", "cap_up": "Capacité hausse", "cap_down": "Capacité baisse"}
LABELS = {"afrr_cap_price_up": "prix capacité hausse", "afrr_cap_price_down": "prix capacité baisse", "spot": "spot",
          "wind_fc": "éolien prévu J-1", "solar_fc": "solaire prévu J-1", "load_fc": "conso prévue J-2",
          "load": "conso réalisée", "afrr_need_up": "besoin RTE hausse", "afrr_need_down": "besoin RTE baisse",
          "hour": "heure", "weekday": "jour de semaine"}
EXPORT = {"up": "AFRR-ACT-UP", "down": "AFRR-ACT-DOWN", "cap_up": "AFRR-CAP-UP", "cap_down": "AFRR-CAP-DOWN"}
QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
Q = {q: i for i, q in enumerate(QUANTILES)}


def _load(name, columns=None):
    return pd.read_parquet(parquet(name), columns=columns)


def _series(df, value, **where):
    """Sous-série filtrée, remise sur la grille 1/4 h UTC (valeurs répétées si le pas est plus long)."""
    for c, k in where.items():
        df = df[df[c] == k]
    s = df.groupby(pd.to_datetime(df["start_date"], utc=True))[value].mean()
    return s.resample(STEP).mean().ffill(limit=3)


def build_grid() -> pd.DataFrame:
    """Grille 1/4 h UTC : cibles et covariables, depuis PICASSO."""
    p = _load("afrr_marginal_price", ["start", "up_marginal_price", "down_marginal_price"])
    p = p.set_index(p["start"].dt.tz_convert("UTC")).drop(columns="start").resample(STEP)
    g = pd.DataFrame({"up": p["up_marginal_price"].mean(), "down": p["down_marginal_price"].mean(),
                      "up_std": p["up_marginal_price"].std(), "down_std": p["down_marginal_price"].std()})

    spot = pd.read_csv(DATA / "spot_france.csv", usecols=["Datetime (UTC)", "Price (EUR/MWhe)"])
    spot = spot.set_index(pd.to_datetime(spot["Datetime (UTC)"], utc=True))["Price (EUR/MWhe)"]
    fc = _load("prevision_eolien_solaire", ["production_type", "start_date", "value"])
    st = _load("consommation", ["type", "start_date", "value"])
    need = _load("capacite_volume", ["direction", "start_date", "volume"])
    proc = _load("capacite_prix", ["direction", "start_date", "price"])
    off = _load("offres_afrr")

    g = pd.concat([g, pd.DataFrame({
        "spot": spot.resample(STEP).ffill(limit=3),
        "wind_fc": _series(fc, "value", production_type="WIND_ONSHORE")
                   + _series(fc, "value", production_type="WIND_OFFSHORE").fillna(0),
        "solar_fc": _series(fc, "value", production_type="SOLAR"),
        "load_fc": _series(st, "value", type="D-2"),
        "afrr_need_up": _series(need, "volume", direction="UP"),
        "afrr_need_down": _series(need, "volume", direction="DOWN"),
        # publié en €/MW par 1/4 h : ×4 pour des €/MW/h
        "afrr_cap_price_up": 4 * _series(proc, "price", direction="UP"),
        "afrr_cap_price_down": 4 * _series(proc, "price", direction="DOWN"),
        "load": _series(st, "value", type="REALISED"),
        "afrr_offer_up": _series(off, "values_UpwardOfferedVolumeaFRR"),
        "afrr_offer_down": _series(off, "values_DownwardOfferedVolumeaFRR"),
        "afrr_offer_price_up": _series(off, "values_UpwardWeightedAveragePriceOfferedVolumeaFRR"),
        "afrr_offer_price_down": _series(off, "values_DownwardWeightedAveragePriceOfferedVolumeaFRR"),
    })], axis=1)
    end = (g.index.max().tz_convert(PARIS).normalize() + pd.Timedelta(days=2)).tz_convert("UTC")
    g = g.reindex(pd.date_range(g.index.min(), end, freq=STEP, inclusive="left"))
    local = g.index.tz_convert(PARIS)
    g["hour"] = local.hour + local.minute / 60
    g["weekday"] = local.weekday
    return g[g.index >= PICASSO]


COVARIATES = ["up", "down", "up_std", "down_std", "spot", "wind_fc", "solar_fc", "load_fc", "afrr_need_up", "afrr_need_down",
              "afrr_cap_price_up", "afrr_cap_price_down", "load", "afrr_offer_up", "afrr_offer_down",
              "afrr_offer_price_up", "afrr_offer_price_down", "hour", "weekday"]
ENERGY_FUTURE = ["load_fc", "afrr_need_up", "afrr_need_down", "hour", "weekday", "spot", "wind_fc", "solar_fc", "afrr_cap_price_up", "afrr_cap_price_down"]
CAPACITY_CANDIDATES = ["spot", "wind_fc", "solar_fc", "load_fc", "load", "afrr_need_up", "afrr_need_down",
                 "afrr_cap_price_up", "afrr_cap_price_down", "hour", "weekday"]
# cible -> (colonne, heure de décision la veille, covariables futures, covariables passées, âge en jours de la veille)
TARGETS = {
    "up": ("up", 18, ENERGY_FUTURE, COVARIATES, 2),
    "down": ("down", 18, ENERGY_FUTURE, COVARIATES, 2),
    "cap_up": ("afrr_cap_price_up", 8, [], [], 1),
    "cap_down": ("afrr_cap_price_down", 8, [], [], 1),
}


def make_input(g, target, origin, horizon, context, covariates):
    col, _, future, past, _ = TARGETS[target]
    ctx = g.loc[:origin - pd.Timedelta(STEP)].iloc[-context:]
    fut = g.loc[origin:].iloc[:horizon]
    item = {"target": ctx[col].to_numpy(float)}
    if covariates and (past or future):
        item["past_covariates"] = {c: ctx[c].to_numpy(float) for c in past if c != col}
        item["future_covariates"] = {c: fut[c].to_numpy(float) for c in future}
    return item


def load_model():
    MODEL.parent.mkdir(exist_ok=True)
    return TSICL(model_path=MODEL)


def export(q, target):
    """Réel et quantiles 10/50/90 au pas de 30 min dans datas/prevision_tsicl_v2.csv, complété à chaque appel."""
    name = EXPORT[target]
    d = q[[f"q{x}" for x in (10, 50, 90)]].resample("30min").mean().tz_convert(PARIS)
    d.columns = [f"{name}-{c.upper()}" for c in d.columns]
    path = DATA / "prevision_tsicl_v2.csv"
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        old.index = pd.to_datetime(old.index, utc=True).tz_convert(PARIS)
        d = d.combine_first(old)
    d[name] = build_grid()[TARGETS[target][0]].resample("30min").mean().tz_convert(PARIS).reindex(d.index)
    d.rename_axis("dateheure").sort_index()[sorted(d.columns)].round(3).to_csv(path)
    return path


def predict(target="up", context=2048):
    """Du dernier prix connu à la fin du lendemain ; les covariables pas encore publiées restent vides."""
    g = build_grid()
    origin = g[TARGETS[target][0]].last_valid_index() + pd.Timedelta(STEP)
    end = (origin.tz_convert(PARIS).normalize() + pd.Timedelta(days=2)).tz_convert("UTC")
    g = g.loc[:end - pd.Timedelta(STEP)]
    horizon = len(g.loc[origin:])
    model = load_model()
    _, q = model.forecast(inputs=[make_input(g, target, origin, horizon, context, True)],
                          prediction_length=horizon, context_length=context, quantile_levels=QUANTILES)
    return pd.DataFrame(q.numpy(), index=g.index[-horizon:], columns=[f"q{int(x * 100)}" for x in QUANTILES])


def backtest(days=60, target="up", context=2048, end=None):
    """Un jour à la fois, prévu la veille à l'heure de décision ; seul J est noté."""
    g = build_grid()
    model = load_model()
    col, hour, *_, lag = TARGETS[target]
    last = min(g[c].last_valid_index() for c in [col] + ["spot"] * bool(TARGETS[target][2])).tz_convert(PARIS).normalize()
    if end:
        last = min(last, pd.Timestamp(end, tz=PARIS))
    rows = []
    for d in pd.date_range(end=last, periods=days, freq="D"):
        origin = (d - pd.Timedelta(hours=24 - hour)).tz_convert("UTC")
        day = g.loc[d.tz_convert("UTC"):(d + pd.Timedelta(days=1)).tz_convert("UTC") - pd.Timedelta(STEP), col]
        horizon = len(g.loc[origin:day.index[-1]])
        out = {"day": d.date(), "index": day.index, "truth": day.to_numpy(), "veille": g[col].shift(lag * 96).loc[day.index].to_numpy()}
        for name, cov in (("tsicl", False), ("tsicl_cov", True))[:1 + bool(TARGETS[target][2])]:
            _, q = model.forecast(inputs=[make_input(g, target, origin, horizon, context, cov)],
                                  prediction_length=horizon, context_length=context, quantile_levels=QUANTILES)
            out[name] = q.numpy()[-len(day):]
        rows.append(out)
    return rows


def metrics(y, q):
    """MAE de Q50 ; pinball et couverture seulement si Q10 et Q90 existent. q : N × 3 (Q10, Q50, Q90)."""
    ok = ~np.isnan(y)
    y, q = y[ok], q[ok]
    res = {"MAE": np.nanmean(np.abs(y - q[:, 1]))}
    if not np.isnan(q[:, [0, 2]]).all():
        e, tau = y[:, None] - q, np.array([0.1, 0.5, 0.9])
        res |= {"pinball": np.mean(np.maximum(tau * e, (tau - 1) * e)),
                "couverture 10-90": np.mean((y >= q[:, 0]) & (y <= q[:, 2]))}
    return res


def point(v):
    """Prévision ponctuelle au format N × 3 (Q50 seul)."""
    return np.column_stack([np.full_like(v, np.nan), v, np.full_like(v, np.nan)])


def scores(rows):
    y = np.concatenate([r["truth"] for r in rows])
    res = {"veille": metrics(y, point(np.concatenate([r["veille"] for r in rows])))}
    for name in [n for n in ("tsicl", "tsicl_cov") if n in rows[0]]:
        res[name] = metrics(y, np.concatenate([r[name] for r in rows])[:, [Q[0.1], Q[0.5], Q[0.9]]])
    return pd.DataFrame(res).T.round(3)


def plot_day(g, row, target, model="tsicl", days_before=2, ax=None):
    import matplotlib.pyplot as plt
    col = TARGETS[target][0]
    d0 = pd.Timestamp(row["day"], tz=PARIS)
    idx = g.loc[d0.tz_convert("UTC"):(d0 + pd.Timedelta(days=1)).tz_convert("UTC") - pd.Timedelta(STEP)].index
    ctx = g.loc[(d0 - pd.Timedelta(days=days_before)).tz_convert("UTC"):idx[0] - pd.Timedelta(STEP), col]
    q, t = row[model], idx.tz_convert(PARIS).tz_localize(None)
    ax = ax or plt.subplots(figsize=(11, 3.6))[1]
    ax.axvspan(t[0], t[-1], color="0.94", zorder=0)
    for x in (t[0], t[-1]):
        ax.axvline(x, color="0.3", ls=":", lw=0.8)
    ax.plot(ctx.index.tz_convert(PARIS).tz_localize(None), ctx, ".", color="tab:red", ms=3, label=f"historique vu par le modèle ({days_before} derniers jours)")
    ax.fill_between(t, q[:, Q[0.05]], q[:, Q[0.95]], color="tab:blue", alpha=0.2, lw=0, label="5–95 %")
    ax.fill_between(t, q[:, Q[0.25]], q[:, Q[0.75]], color="tab:blue", alpha=0.45, lw=0, label="25–75 %")
    ax.plot(t, row["truth"], color="tab:green", lw=1.4, label="réel")
    ax.plot(t, q[:, Q[0.5]], color="tab:blue", lw=1.4, label="TS-ICL (médiane)")
    ax.set_title(f"{NAMES[target]} · {row['day']} · TS-ICL {'+ covariables' if model == 'tsicl_cov' else 'seul (prix uniquement)'}", loc="left")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=True)
    return ax


def plot_profile(rows, target, model="tsicl", ax=None):
    import matplotlib.pyplot as plt
    n = min(len(r["truth"]) for r in rows)
    y = np.nanmean([r["truth"][:n] for r in rows], axis=0)
    q = np.mean([r[model][:n] for r in rows], axis=0)
    t = np.arange(n) / 4
    ax = ax or plt.subplots(figsize=(11, 3.6))[1]
    ax.fill_between(t, q[:, Q[0.05]], q[:, Q[0.95]], color="tab:blue", alpha=0.2, lw=0, label="5–95 %")
    ax.fill_between(t, q[:, Q[0.25]], q[:, Q[0.75]], color="tab:blue", alpha=0.45, lw=0, label="25–75 %")
    ax.plot(t, y, color="tab:green", lw=1.6, label="réel")
    ax.plot(t, q[:, Q[0.5]], color="tab:blue", lw=1.6, label="TS-ICL (médiane)")
    ax.set_xticks(range(0, 25, 3), [f"{h} h" for h in range(0, 25, 3)])
    ax.set_title(f"{NAMES[target]} · profil moyen sur {len(rows)} jours ({rows[0]['day']} → {rows[-1]['day']}) · TS-ICL {'+ covariables' if model == 'tsicl_cov' else 'seul'}", loc="left")
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper left")
    return ax


def report(days=10, end=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, g = ROOT / "assets", build_grid()
    out.mkdir(exist_ok=True)
    res = {t: backtest(days, t, end=end) for t in ("cap_up", "cap_down")}

    fig = plt.figure(figsize=(11, 14))
    grid = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 0.95], hspace=0.55)
    plot_day(g, res["cap_up"][-1], "cap_up", ax=fig.add_subplot(grid[0, :])).set_ylabel("€/MW/h")
    for i, t in enumerate(res, start=1):
        plot_profile(res[t], t, ax=fig.add_subplot(grid[i, :])).set_ylabel("€/MW/h")
    ax = fig.add_subplot(grid[3, 0])
    mae = {t: scores(r)["MAE"] for t, r in res.items()}
    x = np.arange(len(res))
    for k, (name, color) in enumerate((("veille", "0.7"), ("tsicl", "tab:blue"))):
        bars = ax.bar(x + (k - 0.5) * 0.38, [mae[t][name] for t in res], 0.38, color=color,
                      label="veille : prix de J-1 au même 1/4 h" if name == "veille" else "TS-ICL (médiane)")
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, ["capacité hausse", "capacité baisse"])
    ax.set_ylabel("MAE €/MW/h")
    ax.set_title(f"Erreur moyenne, {days} jours", loc="left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    ax = fig.add_subplot(grid[3, 1])
    for t, r in res.items():
        y = np.concatenate([x["truth"] for x in r])
        q = np.concatenate([x["tsicl"] for x in r])
        ok = ~np.isnan(y)
        ax.plot(QUANTILES, (y[ok, None] <= q[ok]).mean(0), "o-", label=NAMES[t])
    ax.plot([0, 1], [0, 1], ":", color="0.4", label="calibration parfaite")
    ax.set_xlabel("niveau du quantile prévu")
    ax.set_ylabel("part des prix réels en dessous")
    ax.set_title("Calibration des quantiles", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "backtest.png", dpi=130, bbox_inches="tight")

    cov = [c for c in CAPACITY_CANDIDATES if not c.startswith("afrr_cap_price")]
    cols = ["afrr_cap_price_up", "afrr_cap_price_down"] + cov
    err = pd.DataFrame({f"erreur {NAMES[t].lower()}": pd.concat(
        [pd.Series(r["truth"] - r["tsicl"][:, Q[0.5]], r["index"]) for r in rows]) for t, rows in res.items()})
    err = err.join(g[cols]).corr(method="spearman").loc[cols, err.columns]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), width_ratios=[len(cols), 2.6])
    for ax, c, title in ((axes[0], g[cols].corr(method="spearman"), "avec le prix (depuis PICASSO)"),
                         (axes[1], err, f"avec l'erreur de TS-ICL\n(réel − médiane, {days} j)")):
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(c.shape[1]), [LABELS.get(x, x) for x in c.columns], rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(cols)), [LABELS[x] for x in cols] if ax is axes[0] else [], fontsize=8)
        for (i, j), v in np.ndenumerate(c.to_numpy()):
            ax.text(j, i, f"{abs(v) if abs(v) < 0.05 else v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
        ax.set_title(f"Corrélation de Spearman {title}", loc="left", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(out / "correlations.png", dpi=130, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--target", choices=list(TARGETS), default="up")
    ap.add_argument("--context", type=int, default=2048, help="pas de 1/4 h d'historique (max 8192, ~80 Ko RAM/jeton)")
    ap.add_argument("--end", help="dernier jour évalué AAAA-MM-JJ (défaut : dernier jour dont les données sont publiées)")
    ap.add_argument("--predict", action="store_true", help="prévision du prochain jour au lieu du backtest")
    ap.add_argument("--report", action="store_true", help="figures du README (capacité) dans assets/")
    a = ap.parse_args()
    if a.report:
        report(a.days, a.end)
    elif a.predict:
        p = predict(a.target, a.context)
        print(p.tz_convert(PARIS).round(1).to_string(), "\n->", export(p, a.target))
    else:
        rows = backtest(a.days, a.target, a.context, a.end)
        best = "tsicl_cov" if "tsicl_cov" in rows[0] else "tsicl"
        q = pd.concat([pd.DataFrame(r[best], r["index"], [f"q{int(x * 100)}" for x in QUANTILES]) for r in rows])
        print(scores(rows), "\n->", export(q, a.target))


if __name__ == "__main__":
    main()
