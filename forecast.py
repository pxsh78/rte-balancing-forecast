"""Prévision du lendemain au 1/4 h des prix aFRR avec TS-ICL v2.

    python forecast.py --target cap_up [--days 30] [--end 2026-11-23]   # backtest
    python forecast.py --predict --target cap_up                          # prévision du lendemain
    python forecast.py --report                                           # figures du README
"""

import argparse

import numpy as np
import pandas as pd
from tsicl import TSICL

from parameters import DATA, DAY, PARIS, PICASSO, ROOT, STEP, parquet

MODEL = ROOT / "models" / "tsicl-v2.ckpt"  # téléchargé depuis Hugging Face au premier lancement
NAMES = {"up": "Activation hausse", "down": "Activation baisse", "cap_up": "Capacité hausse", "cap_down": "Capacité baisse"}
LABELS = {"afrr_cap_price_up": "prix capacité hausse", "afrr_cap_price_down": "prix capacité baisse", "spot": "spot",
          "wind_fc": "éolien prévu J-1", "solar_fc": "solaire prévu J-1", "load_fc": "conso prévue J-2",
          "load": "conso réalisée", "afrr_need_up": "besoin RTE hausse", "afrr_need_down": "besoin RTE baisse",
          "hour": "heure", "weekday": "jour de semaine"}
EXPORT = {"up": "AFRR-ACT-UP", "down": "AFRR-ACT-DOWN", "cap_up": "AFRR-CAP-UP", "cap_down": "AFRR-CAP-DOWN"}
QUANTILES = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
Q = {q: i for i, q in enumerate(QUANTILES)}
OFFERS = (50, 100, 200)  # prix d'offre à la hausse (€/MWh)
DENSITY = (10, 30, 50, 70, 90)  # densité des prix 4 s à la hausse : prix sous lequel passent 10 %, 30 %… du 1/4 h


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
    p = p.set_index(p["start"].dt.tz_convert("UTC")).drop(columns="start")
    up = p["up_marginal_price"]
    p = p.resample(STEP)
    g = pd.DataFrame({"up": p["up_marginal_price"].mean(), "down": p["down_marginal_price"].mean(),
                      "up_std": p["up_marginal_price"].std(), "down_std": p["down_marginal_price"].std()})
    for k in OFFERS:  # gain d'une offre à k, sur les prix 4 s : ce qui dépasse k, 0 sans activation (€/MW/h)
        g[f"gain_{k}"] = (up - k).clip(lower=0).fillna(0).resample(STEP).mean()
    for d in DENSITY:  # prix 0 sans activation
        g[f"p4s_{d}"] = up.fillna(0).resample(STEP).quantile(d / 100)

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
    **{c: (c, 18, ENERGY_FUTURE, COVARIATES, 2)
       for c in [f"gain_{k}" for k in OFFERS] + [f"p4s_{d}" for d in DENSITY]},
}


def decision_time(day, hour):
    """Heure de décision t0 (UTC) pour le jour `day` (minuit, heure de Paris) : la veille à `hour`."""
    return (day - pd.Timedelta(hours=24 - hour)).tz_convert("UTC")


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


def backtest(days=60, target="up", context=2048, end=None, save=None, quantiles=QUANTILES):
    """Un jour à la fois (de 23 à 25 h), prévu la veille à l'heure de décision ; seul J est noté.
    save : fichier .pkl où garder les prévisions, à relire avec pd.read_pickle."""
    g = build_grid()
    model = load_model()
    col, hour, *_, lag = TARGETS[target]
    last = min(g[c].last_valid_index() for c in [col] + ["spot"] * bool(TARGETS[target][2])).tz_convert(PARIS).normalize()
    if end:
        last = min(last, pd.Timestamp(end, tz=PARIS))
    rows = []
    for d in pd.date_range(end=last, periods=days, freq="D"):
        origin = decision_time(d, hour)
        day = g.loc[d.tz_convert("UTC"):(d + pd.DateOffset(days=1)).tz_convert("UTC") - pd.Timedelta(STEP), col]
        horizon = len(g.loc[origin:day.index[-1]])
        out = {"day": d.date(), "index": day.index, "truth": day.to_numpy(), "veille": g[col].shift(lag * DAY).loc[day.index].to_numpy()}
        for name, cov in (("tsicl", False), ("tsicl_cov", True))[:1 + bool(TARGETS[target][2])]:
            mean, q = model.forecast(inputs=[make_input(g, target, origin, horizon, context, cov)],
                                     prediction_length=horizon, context_length=context, quantile_levels=quantiles)
            out[name], out["moyenne"] = q.numpy()[-len(day):], mean.numpy()[-len(day):]  # moyenne : version retenue
        rows.append(out)
    if save:
        pd.to_pickle(rows, save)
    return rows


def metrics(y, q):
    """y : prix réels (série indexée en UTC) ; q : prévision ponctuelle (N) -> MAE, ou Q10, Q50, Q90 (N × 3) -> MAE de Q50,
    pinball, couverture. ± 95 % : incertitude sur la MAE, d'après sa dispersion d'un jour à l'autre."""
    ok = y.notna().to_numpy()
    y, q = y[ok], q[ok]
    e = y.to_numpy()[:, None] - q.reshape(len(y), -1)
    daily = pd.Series(np.abs(e[:, e.shape[1] // 2])).groupby(y.index.tz_convert(PARIS).date)
    res = {"MAE": np.nanmean(np.abs(e[:, e.shape[1] // 2])), "± 95 %": 1.96 * daily.mean().sem()}
    if q.ndim == 1:
        return res
    tau = np.array([0.1, 0.5, 0.9])
    return res | {"pinball": np.mean(np.maximum(tau * e, (tau - 1) * e)),
                  "couverture 10-90": np.mean((e[:, 0] >= 0) & (e[:, 2] <= 0))}


def best(rows):
    """Version de TS-ICL retenue : avec covariables si la cible en a."""
    return "tsicl_cov" if "tsicl_cov" in rows[0] else "tsicl"


def scores(rows):
    y = pd.concat([pd.Series(r["truth"], r["index"]) for r in rows])
    res = {"veille": metrics(y, np.concatenate([r["veille"] for r in rows]))}
    for name in [n for n in ("tsicl", "tsicl_cov") if n in rows[0]]:
        res[name] = metrics(y, np.concatenate([r[name] for r in rows])[:, [Q[0.1], Q[0.5], Q[0.9]]])
    return pd.DataFrame(res).T.round(3)


def coverage_4s(rows, target):
    """Part des prix d'activation 4 s compris entre Q10 et Q90 du 1/4 h (version retenue de TS-ICL)."""
    q = pd.concat([pd.DataFrame(r[best(rows)][:, [Q[0.1], Q[0.9]]], r["index"], ["q10", "q90"]) for r in rows])
    p = _load("afrr_marginal_price", ["start", f"{target}_marginal_price"]).dropna().set_axis(["start", "price"], axis=1)
    p = p.assign(start=p["start"].dt.tz_convert("UTC").dt.floor(STEP)).join(q, on="start", how="inner")
    return p["price"].between(p["q10"], p["q90"]).mean()


def plot_day(g, row, target, ax, days_before=2):
    """Un jour J prévu (version retenue de TS-ICL), après l'historique du prix jusqu'à l'heure de décision."""
    col, hour = TARGETS[target][:2]
    d0 = pd.Timestamp(row["day"], tz=PARIS)
    past = g[col].tz_convert(PARIS).loc[d0 - pd.Timedelta(days=days_before):]
    past = past[past.index < decision_time(d0, hour)]
    q, t = row[best([row])], row["index"].tz_convert(PARIS)
    ax.plot(past, ".", color="tab:red", ms=3, label=f"historique jusqu'à J-1 {hour} h")
    for lo, hi, alpha in ((0.1, 0.9, 0.2), (0.25, 0.75, 0.45)):
        ax.fill_between(t, q[:, Q[lo]], q[:, Q[hi]], color="tab:blue", alpha=alpha, lw=0, label=f"{lo * 100:.0f}–{hi * 100:.0f} %")
    ax.plot(t, row["truth"], color="tab:green", lw=1.4, label="réel")
    ax.plot(t, q[:, Q[0.5]], color="tab:blue", lw=1.4, label="médiane")
    ax.xaxis_date(PARIS)
    ax.set_title(f"{NAMES[target]} · {d0:%d/%m/%Y} · TS-ICL {'+ covariables' if best([row]) == 'tsicl_cov' else 'seul'}", loc="left")
    ax.margins(y=0.17)  # place pour la légende
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper left", columnspacing=1.2)


def plot_profile(y, q, title, ax, bands=((0.1, 0.9), (0.25, 0.75))):
    """Journée moyenne : à chaque heure (Paris), moyenne sur les jours du prix réel y et des quantiles prévus q."""
    y_mean, q_mean = (d.tz_convert(PARIS).groupby(lambda t: t.hour + t.minute / 60).mean() for d in (y, q))
    for (lo, hi), alpha in zip(bands, (0.2, 0.45)):
        ax.fill_between(q_mean.index, q_mean[lo], q_mean[hi], color="tab:blue", alpha=alpha, lw=0, label=f"{lo * 100:.0f}–{hi * 100:.0f} %")
    ax.plot(y_mean, color="tab:green", lw=1.6, label="réel")
    ax.plot(q_mean[0.5], color="tab:blue", lw=1.6, label="médiane")
    ax.set_xticks(range(0, 25, 3), [f"{h} h" for h in range(0, 25, 3)])
    ax.set_title(title, loc="left")
    ax.margins(y=0.17)  # place pour la légende
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper left", columnspacing=1.2)


def plot_mae(res, targets, unit, ax):
    """Barres : un groupe par cible, de la plus grande erreur à la plus petite. res : MAE et ± 95 % par (cible, modèle)."""
    colors = {"veille": "0.7", "linéaire": "#f3c98b", "boosting": "#e8a33d", "forêt": "#b9770e", "TS-ICL": "tab:blue"}
    mae, ci = (res[c].unstack().loc[targets, list(colors)] for c in ("MAE", "± 95 %"))
    order = mae.rank(axis=1, ascending=False)
    for name, color in colors.items():
        x = np.arange(len(targets)) + (order[name] - 3) * 0.16
        bars = ax.bar(x, mae[name], 0.16, color=color, label=name, yerr=ci[name], ecolor="0.3", capsize=3)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(range(len(targets)), [NAMES[t] for t in targets])
    ax.set_ylabel(f"MAE {unit}")
    ax.set_title("Erreur moyenne (barres : ± 95 %)", loc="left")
    ax.set_ylim(0, (mae + ci).max().max() * 1.35)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")


def plot_calibration(res, targets, ax):
    for t in targets:
        y = np.concatenate([r["truth"] for r in res[t]])
        q = np.concatenate([r[best(res[t])] for r in res[t]])
        ok = ~np.isnan(y)
        ax.plot(QUANTILES, (y[ok, None] <= q[ok]).mean(0), "o-", label=NAMES[t])
    ax.plot([0, 1], [0, 1], ":", color="0.4", label="calibration parfaite")
    ax.set_xlabel("niveau du quantile prévu")
    ax.set_ylabel("part des prix réels en dessous")
    ax.set_title("Calibration des quantiles de TS-ICL", loc="left")
    ax.legend(frameon=False, fontsize=8)


def report(days=30, end="2026-11-23"):
    """Figures du README. Erreurs des modèles appris lues dans assets/mae_modeles_appris.csv (notebook 04)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, g = ROOT / "assets", build_grid()
    out.mkdir(exist_ok=True)
    res = {t: backtest(days, t, end=end) for t in NAMES}
    mae = pd.read_csv(out / "mae_modeles_appris.csv", index_col=[0, 1])
    for t, r in res.items():
        mae.loc[(t, "TS-ICL"), :] = scores(r).loc[best(r), mae.columns]

    fig, axes = plt.subplots(4, 2, figsize=(15, 15), gridspec_kw={"hspace": 0.4, "wspace": 0.14})
    for col, (targets, unit) in enumerate(((["cap_up", "cap_down"], "€/MW/h"), (["up", "down"], "€/MWh"))):
        for row, t in enumerate(targets):
            r, period = res[t], f"{res[t][0]['day']:%d/%m} au {res[t][-1]['day']:%d/%m/%Y}"
            plot_profile(pd.concat([pd.Series(x["truth"], x["index"]) for x in r]),
                         pd.concat([pd.DataFrame(x[best(r)], x["index"], QUANTILES) for x in r]),
                         f"{NAMES[t]} · TS-ICL · journée moyenne du {period}", axes[row, col])
            axes[row, col].set_ylabel(unit)
        plot_mae(mae, targets, unit, axes[2, col])
        plot_calibration(res, targets, axes[3, col])
    fig.savefig(out / "backtest.png", dpi=130, bbox_inches="tight")

    cov = [c for c in CAPACITY_CANDIDATES if not c.startswith("afrr_cap_price")]
    cols = ["afrr_cap_price_up", "afrr_cap_price_down"] + cov
    err = pd.DataFrame({f"erreur {NAMES[t].lower()}": pd.concat(
        [pd.Series(r["truth"] - r["tsicl"][:, Q[0.5]], r["index"]) for r in res[t]]) for t in ("cap_up", "cap_down")})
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
    ap.add_argument("--save", help="fichier .pkl où garder les prévisions du backtest")
    ap.add_argument("--predict", action="store_true", help="prévision du prochain jour au lieu du backtest")
    ap.add_argument("--report", action="store_true", help="figures du README dans assets/ (~1 h)")
    a = ap.parse_args()
    if a.report:
        report()
    elif a.predict:
        p = predict(a.target, a.context)
        print(p.tz_convert(PARIS).round(1).to_string(), "\n->", export(p, a.target))
    else:
        rows = backtest(a.days, a.target, a.context, a.end, a.save)
        q = pd.concat([pd.DataFrame(r[best(rows)], r["index"], [f"q{int(x * 100)}" for x in QUANTILES]) for r in rows])
        if a.target in ("up", "down"):
            print(f"prix 4 s entre Q10 et Q90 : {coverage_4s(rows, a.target):.0%}")
        print(scores(rows))
        if a.target in EXPORT:
            print("->", export(q, a.target))


if __name__ == "__main__":
    main()
