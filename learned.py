"""Modèles appris (scikit-learn) comparés à TS-ICL, sur les mêmes jours et avec les mêmes informations à l'heure de décision.

    from learned import compare
    compare("up")                                   # tous les modèles de MODELS
    compare("cap_up", models={"boosting": MODELS["boosting"]})
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from forecast import TARGETS, build_grid, decision_time, metrics
from parameters import DAY, PARIS, STEP

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)  # à prévoir ; 0,1, 0,5 et 0,9 servent aux scores
SCORED = [QUANTILES.index(q) for q in (0.1, 0.5, 0.9)]
CONTEXT_DAYS = 21  # même fenêtre que TS-ICL (2 048 quarts d'heure)


class QuantileForest(BaseEstimator):
    """Forêt aléatoire qui rend un quantile des prix rangés dans les mêmes feuilles, au lieu de leur moyenne (Meinshausen, 2006)."""

    def __init__(self, quantile=0.5, n_estimators=200, min_samples_leaf=50, max_features=0.5):
        self.quantile, self.n_estimators = quantile, n_estimators
        self.min_samples_leaf, self.max_features = min_samples_leaf, max_features

    def fit(self, X, y):
        self.forest_ = RandomForestRegressor(self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                                            max_features=self.max_features, n_jobs=-1, random_state=0).fit(X, y)
        order = np.argsort(np.asarray(y))
        self.y_ = np.asarray(y)[order]
        leaves = self.forest_.apply(X)[order]
        self.encoder_ = OneHotEncoder(dtype=np.float32).fit(leaves)
        Z = self.encoder_.transform(leaves)
        self.weights_ = Z.multiply(1 / (Z.sum(axis=0) * self.n_estimators)).T.tocsr()  # poids de chaque prix, par feuille
        return self

    def predict(self, X):
        w = (self.encoder_.transform(self.forest_.apply(X)) @ self.weights_).toarray()
        return self.y_[(w.cumsum(axis=1) >= self.quantile).argmax(axis=1)]


# Paramètres choisis sur le mois qui précède le test. Les NaN sont imputés, sauf pour le boosting qui les gère lui-même.
MODELS = {
    "linéaire": make_pipeline(SimpleImputer(), StandardScaler(), QuantileRegressor(alpha=0.01, solver="highs")),
    "boosting": HistGradientBoostingRegressor(loss="quantile", learning_rate=0.03, max_leaf_nodes=15, max_iter=300,
                                              random_state=0),
    "forêt": make_pipeline(SimpleImputer(), QuantileForest(n_estimators=200, min_samples_leaf=50, max_features=0.5)),
}

# Capacité : TS-ICL tourne sans covariables, les modèles appris reçoivent celles connues à 8 h (README, Entrées du modèle).
CAPACITY_INPUTS = (["load_fc", "afrr_need_up", "afrr_need_down", "hour", "weekday"],
                   ["spot", "wind_fc", "solar_fc", "load", "afrr_cap_price_up", "afrr_cap_price_down"])


class Learned:
    """Estimateur scikit-learn appris une fois par quantile, comme TS-ICL ; Q50, la médiane, est notée par la MAE."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.param = next(k for k in estimator.get_params() if k.split("__")[-1] == "quantile")

    def fit(self, X, y):
        self.fitted = [clone(self.estimator).set_params(**{self.param: q}).fit(X, y) for q in QUANTILES]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.fitted])


def window(s, t0, days):
    """Dernière valeur, moyenne et écart-type de s sur les `days` jours précédant chaque t0 (t0 exclu)."""
    stats = {t: s.loc[t - pd.Timedelta(days=days):t - pd.Timedelta(STEP)] for t in t0.unique()}
    stats = {t: (w.iloc[-1] if len(w) else np.nan, w.mean(), w.std()) for t, w in stats.items()}
    return pd.DataFrame([stats[t] for t in t0], index=t0.index, columns=["dernier", f"moy{days}j", f"et{days}j"])


def dataset(g, target):
    """Entrées de chaque 1/4 h t, construites uniquement sur ce qui précède t0, comme le contexte de TS-ICL :
    même 1/4 h les 21 jours précédents (vide si ≥ t0), dernier prix connu, moyenne et écart-type sur 1, 7 et 21 jours,
    covariables passées (dernière valeur, moyenne sur 1 jour) et covariables futures en t."""
    col, hour, future, past, _ = TARGETS[target]
    future, past = (future, past) if future else CAPACITY_INPUTS
    past = [c for c in past if c not in (col, "hour", "weekday")]
    t0 = pd.Series(decision_time(g.index.tz_convert(PARIS).normalize(), hour), index=g.index)
    known = lambda k: g.index - pd.Timedelta(days=k) < t0  # le même 1/4 h k jours plus tôt est-il connu à t0 ?
    price = [window(g[col], t0, d) for d in (1, 7, CONTEXT_DAYS)]
    cols = [g[future],
            *[g[col].shift(k * DAY).where(known(k)).rename(f"{col}_j{k}") for k in range(1, CONTEXT_DAYS + 1)],
            price[0].add_prefix(f"{col}_"), *[p.drop(columns="dernier").add_prefix(f"{col}_") for p in price[1:]],
            *[window(g[c], t0, 1).drop(columns="et1j").add_prefix(f"{c}_") for c in past]]
    return pd.concat(cols, axis=1), g[col], t0


def compare(target="up", models=MODELS, end="2026-11-23", days=30, save=None):
    """Entraînement sur les 1/4 h antérieurs à la première décision du test, note sur les `days` jours finissant à `end`.
    save : fichier .pkl où garder les prévisions {modèle: prévision}, à relire avec pd.read_pickle."""
    X, y, t0 = dataset(build_grid(), target)
    day = X.index.tz_convert(PARIS).normalize()
    last = pd.Timestamp(end, tz=PARIS)
    test = (day > last - pd.DateOffset(days=days)) & (day <= last)
    train = (X.index < t0[test].min()) & y.notna()
    pred = {"veille": y.shift(TARGETS[target][4] * DAY)[test].to_numpy()}
    pred |= {name: Learned(est).fit(X[train], y[train]).predict(X[test]) for name, est in models.items()}
    if save:
        pd.to_pickle({"réel": y[test]} | pred, save)
    return pd.DataFrame({name: metrics(y[test], q if q.ndim == 1 else q[:, SCORED]) for name, q in pred.items()}).T
