"""
common.py — Helpers shared by the analysis scripts: loading the 5 km grid, maps and
covariates, error metrics, density-ratio weights, strata, and USGS API paging.
"""
import json, ssl, sys, time, urllib.error, urllib.request
import numpy as np
from config import WORK, ALL_MAPS, NULL_DEPTH, CONFINED_CODES, AI_BREAKS, RELIEF_BREAKS, CA_BUNDLE


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_grid():
    """grid.npz as a dict: 5 km maps, transform, crs, and (after 10_domain.py) valid and wells."""
    return dict(np.load(WORK + 'grid.npz', allow_pickle=True))


def load_maps(G, names=None):
    """{result name: 5 km array} for the maps in `names` (default: config.ALL_MAPS)."""
    names = list(ALL_MAPS) if names is None else names
    return {k: G[ALL_MAPS[k]] for k in names}


def load_features():
    """feat.npz as a dict of 5 km covariate arrays."""
    return dict(np.load(WORK + 'feat.npz'))


def null_map(like):
    """The 'Null_10m' candidate: config.NULL_DEPTH everywhere."""
    return np.full_like(like, NULL_DEPTH, dtype='f4')


def load_obs_wells(tag='', valid=None, nonconfined=True):
    """Per-well table from 10_domain.py (ltm_wells{tag}.pkl), optionally non-confined only and
    restricted to cells where `valid` is True."""
    import pandas as pd
    D = pd.read_pickle(WORK + f'ltm_wells{tag}.pkl')
    if nonconfined:
        D = D[~D.aqfr_type_cd.isin(CONFINED_CODES)]
    if valid is not None:
        D = D[valid[D.ci.values, D.cj.values]]
    return D.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def slog(a):
    """Signed log, sign(d)·log10(|d|+1): depths above the land surface (negative) stay negative."""
    return np.sign(a) * np.log10(np.abs(a) + 1)


def slog_inv(y):
    return np.sign(y) * (10 ** np.abs(y) - 1)


def metrics(obs, pred, w=None):
    """Error of `pred` against `obs` (same length), optionally weighted by `w`:
    rmse, bias (mean pred − obs), mae, rmse_log and r_log (Pearson r of signed-log depths)."""
    obs = np.asarray(obs, 'f8'); pred = np.asarray(pred, 'f8')
    w = np.ones(len(obs)) if w is None else np.asarray(w, 'f8')
    w = w / w.sum(); e = pred - obs; lo, lp = slog(obs), slog(pred)
    c = np.cov(lo, lp, aweights=w)
    r = c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]) if c[0, 0] > 0 and c[1, 1] > 0 else np.nan   # NaN for a constant map
    return dict(rmse=float(np.sqrt(np.sum(w * e ** 2))), bias=float(np.sum(w * e)),
                mae=float(np.sum(w * np.abs(e))), rmse_log=float(np.sqrt(np.sum(w * (lp - lo) ** 2))),
                r_log=float(r))


def rmse(obs, pred, w=None):
    w = np.ones(len(obs)) if w is None else w
    return float(np.sqrt(np.sum(w * (pred - obs) ** 2) / np.sum(w)))


# ---------------------------------------------------------------------------
# Reweighting to the land
# ---------------------------------------------------------------------------
def density_ratio(X_wells, X_land, kind='hgb', cap=0.99):
    """Weights that make well cells represent the land, w = P(land|x) / P(well|x).

    A classifier separates well cells (label 1) from an equal number of land cells (label 0).
    With balanced classes, (1 − p) / p estimates the density ratio. Probabilities are
    out-of-fold (stratified, shuffled 5-fold), so a cell's weight never comes from a model
    trained on that well-cell sample. A cell drawn in both samples can still appear in the 
    training folds as a land cell. Weights are capped at the `cap` quantile (None = no cap).
    kind: 'hgb' gradient boosting (main) or 'logit' logistic regression with squared terms.
    Returns (weights, AUC)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    X = np.vstack([X_wells, X_land]); y = np.r_[np.ones(len(X_wells)), np.zeros(len(X_land))]
    if kind == 'hgb':
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    else:
        clf = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                            LogisticRegression(max_iter=2000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method='predict_proba')[:, 1]
    pw = np.clip(p[:len(X_wells)], 1e-3, 1 - 1e-3); w = (1 - pw) / pw
    if cap is not None:
        w = np.minimum(w, np.quantile(w, cap))
    return w, float(roc_auc_score(y, p))


def ess(w):
    """Kish effective sample size."""
    return float(w.sum() ** 2 / (w ** 2).sum())


def weighted_median(x, w):
    s = np.argsort(x); cw = np.cumsum(w[s]) / w.sum()
    return float(x[s][np.searchsorted(cw, 0.5)])


def strata(F):
    """Aridity class (0-4), relief class (0-3) and the combined stratum (0-19) for every cell."""
    ab = np.digitize(F['AI'], AI_BREAKS); rb = np.digitize(F['relief'], RELIEF_BREAKS)
    return ab, rb, ab * (len(RELIEF_BREAKS) + 1) + rb


# ---------------------------------------------------------------------------
# USGS Water Data OGC API
# ---------------------------------------------------------------------------
def ssl_context():
    return ssl.create_default_context(cafile=CA_BUNDLE) if CA_BUNDLE else ssl.create_default_context()


def get_json(url, ctx, tries=10):
    """GET a JSON page with retries (longer waits after HTTP 429, rate limiting)."""
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, context=ctx, timeout=300) as r:
                return json.load(r)
        except Exception as e:
            slow = isinstance(e, urllib.error.HTTPError) and e.code == 429
            print('retry', a + 1, e, flush=True); time.sleep((60 if slow else 10) * (a + 1))
    sys.exit('failed: ' + url)


def next_link(page):
    return next((l['href'] for l in page.get('links', []) if l['rel'] == 'next'), None)
