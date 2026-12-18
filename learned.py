"""Modèles appris (scikit-learn) comparés à TS-ICL, sur les mêmes jours et avec les mêmes informations à l'heure de décision.

    from learned import compare
    compare("up")                                   # tous les modèles de MODELS
    compare("cap_up", models={"boosting": MODELS["boosting"]})
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecast import TARGETS, build_grid, metrics, point
from parameters import PARIS

QUANTILES = (0.1, 0.5, 0.9)
DAY = 96  # quarts d'heure par jour
CONTEXT_DAYS = 21  # même fenêtre que TS-ICL (2 048 quarts d'heure)

# Modèle et réglages essayés ; le meilleur est choisi sur la validation (le mois avant le test), jamais sur le test.
MODELS = {
    "linéaire": (make_pipeline(SimpleImputer(), StandardScaler(), QuantileRegressor(solver="highs")),
                 {"quantileregressor__alpha": [0, 0.01]}),
    "boosting": (HistGradientBoostingRegressor(loss="quantile", max_iter=300, random_state=0),
                 {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 63]}),
    "forêt": (make_pipeline(SimpleImputer(), RandomForestRegressor(n_estimators=200, max_features=0.5, n_jobs=-1, random_state=0)),
              {"randomforestregressor__min_samples_leaf": [5, 20, 50]}),
    "perceptron": (make_pipeline(SimpleImputer(), StandardScaler(),
                                 MLPRegressor(early_stopping=True, max_iter=500, random_state=0)),
                   {"mlpregressor__hidden_layer_sizes": [(32,), (64, 64)], "mlpregressor__alpha": [1e-3, 1e-2]}),
}

# Capacité : TS-ICL tourne sans covariables, les modèles appris reçoivent celles connues à 8 h (README, Entrées du modèle).
CAPACITY_INPUTS = (["load_fc", "afrr_need_up", "afrr_need_down", "hour", "weekday"],
                   ["spot", "wind_fc", "solar_fc", "load", "afrr_cap_price_up", "afrr_cap_price_down"])


class Learned:
    """Estimateur scikit-learn, appris une fois par quantile s'il en a un paramètre, sinon une seule fois (prévision ponctuelle)."""

    def __init__(self, estimator, quantiles=QUANTILES):
        self.estimator, self.quantiles = estimator, quantiles
        self.param = next((k for k in estimator.get_params() if k.split("__")[-1] == "quantile"), None)

    def fit(self, X, y):
        qs = self.quantiles if self.param else [0.5]
        self.fitted = {q: clone(self.estimator).set_params(**({self.param: q} if self.param else {})).fit(X, y)
                       for q in qs}
        return self

    def predict(self, X):
        """N × len(quantiles), NaN pour les quantiles que le modèle ne sait pas donner."""
        return np.column_stack([self.fitted[q].predict(X) if q in self.fitted else np.full(len(X), np.nan)
                                for q in self.quantiles])


def decision_time(index, hour):
    """Heure de décision t0 de chaque 1/4 h : la veille de son jour (heure de Paris), à `hour`, comme dans forecast.backtest."""
    day = index.tz_convert(PARIS).normalize()
    return pd.Series(day - pd.Timedelta(hours=24 - hour), index=index).dt.tz_convert("UTC")


def window(s, t0, days):
    """Valeur, moyenne et écart-type de s sur les `days` jours précédant chaque t0 (t0 exclu)."""
    out = {}
    for t in t0.unique():
        w = s.loc[t - pd.Timedelta(days=days):t - pd.Timedelta(minutes=15)]
        out[t] = (w.iloc[-1] if len(w) else np.nan, w.mean(), w.std())
    return pd.DataFrame([out[t] for t in t0], index=t0.index, columns=["dernier", f"moy{days}j", f"et{days}j"])


def dataset(g, target):
    """Entrées de chaque 1/4 h t, construites uniquement sur ce qui précède t0, comme le contexte de TS-ICL :
    même 1/4 h les 21 jours précédents (vide si ≥ t0), dernier prix connu, moyenne et écart-type sur 1, 7 et 21 jours,
    covariables passées (dernière valeur, moyenne sur 1 jour) et covariables futures en t."""
    col, hour, future, past, _ = TARGETS[target]
    future, past = (future, past) if future else CAPACITY_INPUTS
    past = [c for c in past if c not in (col, "hour", "weekday")]
    t0 = decision_time(g.index, hour)
    known = lambda k: g.index - pd.Timedelta(days=k) < t0  # le même 1/4 h k jours plus tôt est-il connu à t0 ?
    cols = [g[future]]
    cols += [g[col].shift(k * DAY).where(known(k)).rename(f"{col}_j{k}") for k in range(1, CONTEXT_DAYS + 1)]
    cols += [window(g[col], t0, d).iloc[:, int(d > 1):].add_prefix(f"{col}_") for d in (1, 7, CONTEXT_DAYS)]
    cols += [window(g[c], t0, 1).iloc[:, :2].add_prefix(f"{c}_") for c in past]
    return pd.concat(cols, axis=1), g[col], t0


def split(X, y, t0, end, days):
    """Masques apprentissage / validation / test, dans l'ordre du temps. Test : les `days` jours finissant à `end` ;
    validation : les `days` jours d'avant. Chaque jeu d'apprentissage s'arrête à ce que voit TS-ICL à la première
    décision du jeu suivant (1/4 h antérieurs à son t0)."""
    day = X.index.tz_convert(PARIS).normalize()
    last = pd.Timestamp(end, tz=PARIS)
    first = last - pd.DateOffset(days=days - 1)  # DateOffset : jours calendaires, juste au changement d'heure
    test = (day >= first) & (day <= last)
    val = (day >= first - pd.DateOffset(days=days)) & (day < first)
    before = lambda m: (X.index < t0[m].min()) & y.notna()
    return before(val), val, before(test), test


def select(estimator, grid, X, y, fit, val):
    """Réglage qui minimise le pinball (la MAE pour une prévision ponctuelle) sur la validation."""
    def score(params):
        m = metrics(y[val].to_numpy(), Learned(clone(estimator).set_params(**params)).fit(X[fit], y[fit]).predict(X[val]))
        return m.get("pinball", m["MAE"])
    return min(ParameterGrid(grid), key=score)


def compare(target="up", models=MODELS, end="2026-11-23", days=30):
    """Choix des réglages sur la validation, réapprentissage sur tout ce qui précède le test, note sur le test."""
    X, y, t0 = dataset(build_grid(), target)
    fit, val, train, test = split(X, y, t0, end, days)
    yt = y[test].to_numpy()
    res = {"veille": metrics(yt, point(y.shift(TARGETS[target][4] * DAY)[test].to_numpy()))}
    for name, (est, grid) in models.items():
        params = select(est, grid, X, y, fit, val)
        res[name] = metrics(yt, Learned(clone(est).set_params(**params)).fit(X[train], y[train]).predict(X[test]))
        res[name]["réglage"] = params
    return pd.DataFrame(res).T
