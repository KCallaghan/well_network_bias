"""
14_synthetic30.py — Synthetic-truth experiment at 30 arc-seconds (resolution check).

Run after 13_grid30.py.

As 11_synthetic.py, with the five maps of the 30" grid (Zell, Fan 2017, WTM, Janssen, Ma)
each in turn as truth, the others plus the 10 m null as candidates. Differences:
  * 30" pixels shrink northward: true scores are weighted by cos(latitude), random pixels are
    drawn with probability proportional to cos(latitude), and grid points sit on an
    equal-area (EPSG:5070) grid, so sampled scores are plain means. Each well counts once.
  * One sample size, config.N30 (1,000), with config.R30 draws, plus the matched size
    (n = number of distinct well pixels, config.R_MATCH draws).
Also: rankings (true, all wells, accuracy over the draws), depth strata (Zell truth,
area-weighted) and medians at wells vs over the domain.

Output  WORK/results30.json
Runtime about 10 minutes.
"""
from config import WORK, FIT_TO_NWIS, ML_MAPS, N30, R30, R_MATCH, DEPTH_BINS, NULL_DEPTH
from common import metrics
import json
import numpy as np
from pyproj import Transformer

G = np.load(WORK + 'grid30.npz'); valid = G['valid']; H, W = valid.shape
y1, x0, d = float(G['y1']), float(G['x0']), float(G['d'])
maps = {'Zell2020': G['zell'], 'Fan2017': G['fan'], 'WTM2025': G['wtm'], 'JanssenV3_ML': G['jan'], 'Ma2026_ML': G['ma']}
wi, wj = G['wi'], G['wj']
coslat = np.cos(np.radians(y1 - (np.arange(H) + 0.5) * d))
vi, vj = np.nonzero(valid); aw = coslat[vi]; p_area = aw / aw.sum()
uw = np.unique(wi * W + wj); uI, uJ = uw // W, uw % W  #well cells
rng = np.random.default_rng(0)
KEYS = ('rmse', 'bias', 'rmse_log', 'r_log')
kind = lambda k: 'null' if k == 'Null_10m' else ('ML' if k in ML_MAPS else 'physical')
to_lonlat = Transformer.from_crs('EPSG:5070', 'EPSG:4326', always_xy=True) #used to map gridded samples to the 30 arcsecond raster
area_m2 = aw.sum() * (np.radians(d) * 6371000.0) ** 2


def grid_sample(n):
    """About n points of an equal-area square grid (CONUS Albers) with a random offset."""
    s = np.sqrt(area_m2 / n); ox, oy = rng.uniform(0, s, 2)
    X, Y = np.meshgrid(np.arange(-2.5e6 + ox, 2.4e6, s), np.arange(0 + oy, 3.3e6, s))
    lo, la = to_lonlat.transform(X.ravel(), Y.ravel())
    i = np.floor((y1 - la) / d).astype(int); j = np.floor((lo - x0) / d).astype(int)
    k = (i >= 0) & (i < H) & (j >= 0) & (j < W); i, j = i[k], j[k]
    k = valid[i, j]; return i[k], j[k]


#area-weighted random sampling
def random_sample(n):
    k = rng.choice(len(vi), n, p=p_area); return vi[k], vj[k]


def cv(cn, i, j):
    return np.full(len(i), NULL_DEPTH, 'f4') if cn == 'Null_10m' else maps[cn][i, j]


pairs = [(t, c) for t in maps for c in list(maps) + ['Null_10m'] if c != t]
out = {}
for tn, cn in pairs:
    T = maps[tn]
    out[f'{tn}|{cn}'] = {'truth_kind': kind(tn), 'cand_kind': kind(cn),
                         'both_fit_to_nwis': tn in FIT_TO_NWIS and cn in FIT_TO_NWIS,
                         'true': metrics(T[vi, vj], cv(cn, vi, vj), aw),
                         'wells_all': metrics(T[wi, wj], cv(cn, wi, wj)),
                         'wells_declustered': metrics(T[uI, uJ], cv(cn, uI, uJ))}


def score_sample(tag, i, j):
    for tn, cn in pairs:
        m = metrics(maps[tn][i, j], cv(cn, i, j))
        o = out[f'{tn}|{cn}'].setdefault(tag, {k: [] for k in KEYS})
        for k in KEYS:
            o[k].append(m[k])


draws = {'wells': lambda: (lambda k: (wi[k], wj[k]))(rng.choice(len(wi), N30, replace=False)),
         'random': lambda: random_sample(N30), 'grid': lambda: grid_sample(N30)}
for dn, f in draws.items():
    for r in range(R30):
        score_sample(f'{dn}_{N30}', *f())
    print(dn, 'done', flush=True)
for r in range(R_MATCH):
    score_sample('random_match', *random_sample(len(uw)))
    score_sample('grid_match', *grid_sample(len(uw)))
out['_meta'] = {'n_match': int(len(uw)), 'n_wells': int(len(wi)), 'R': R30, 'R_match': R_MATCH, 'n': N30}

#check to see whether simulations are ranked correctly by well samples
for tn in maps:
    keys = [f'{tn}|{c}' for c in list(maps) + ['Null_10m'] if c != tn]
    true_order = sorted(keys, key=lambda k: out[k]['true']['rmse'])
    wells_order = sorted(keys, key=lambda k: out[k]['wells_all']['rmse'])
    acc = {dn: float(np.mean([sorted(keys, key=lambda k: out[k][f'{dn}_{N30}']['rmse'][r]) == true_order
                              for r in range(R30)])) for dn in draws}
    out[f'rank_{tn}'] = dict(true=[(k.split('|')[1], round(out[k]['true']['rmse'], 1)) for k in true_order],
                             wells=[(k.split('|')[1], round(out[k]['wells_all']['rmse'], 1)) for k in wells_order],
                             accuracy=acc)
    print(tn, out[f'rank_{tn}'], flush=True)

#check fractions of the domain with different WTD values in the Zell map
T = maps['Zell2020']; nb = len(DEPTH_BINS) - 1
ba = np.digitize(T[vi, vj], DEPTH_BINS) - 1; bw = np.digitize(T[wi, wj], DEPTH_BINS) - 1
out['strata_area_frac'] = [float(aw[ba == b].sum() / aw.sum()) for b in range(nb)]
out['strata_well_frac'] = [float((bw == b).mean()) for b in range(nb)]
for k, a in maps.items():
    out[f'median_{k}'] = dict(domain=float(np.median(a[vi, vj])), wells=float(np.median(a[wi, wj])))
json.dump(out, open(WORK + 'results30.json', 'w'))
