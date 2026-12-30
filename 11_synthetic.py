"""
11_synthetic.py — Synthetic-truth experiment at 5 km: does validation at wells give the
right score?

Each of the seven WTD simulations in turn plays the true water table. Every other simulation,
and a null model of 10 m everywhere, is a candidate. Because the truth is known everywhere, 
each candidate's TRUE error over all valid cells can be compared with the error REPORTED at:
  wells   the synthetic-test wells (non-confined observation wells, 10_domain.py; we do both 
individual wells and well cells)
  random  cells drawn uniformly over the valid domain (an equal-area grid)
  grid    a regular square grid of cells with a random offset
If the wells sampled the land fairly, well scores would scatter around the true score
as the random and grid scores do.

Pairs of maps that were both fitted to NWIS wells (config.FIT_TO_NWIS) may agree at the
wells partly because of that shared calibration; they carry 'both_fit_to_nwis'.

Output  WORK/results.json, keyed "Truth|Candidate":
  truth_kind, cand_kind, both_fit_to_nwis
  true               metrics over every valid cell
  wells_all          at every well (a cell with many wells counts many times)
  wells_declustered  one value per cell that holds a well
  {wells,random,grid}_{n}   lists over config.R draws for n in config.SAMPLE_SIZES
  random_match, grid_match  lists over config.R_MATCH draws with n = the number of distinct
                     well cells (compare with wells_declustered)
  metrics: rmse, bias (candidate − truth), mae, rmse_log, r_log (signed log, common.py)
and '_meta'.
Runtime about 5 minutes.
"""
from config import WORK, ML_MAPS, FIT_TO_NWIS, SAMPLE_SIZES, R, R_MATCH
from common import load_grid, load_maps, null_map, metrics
import json
import numpy as np

G = load_grid(); valid = G['valid']; h, w = valid.shape
maps = load_maps(G)
wi, wj = G['wi'], G['wj']
vi, vj = np.nonzero(valid)
ucell = np.unique(wi * w + wj); ui, uj = ucell // w, ucell % w  #get the well cells
rng = np.random.default_rng(0)
KEYS = ('rmse', 'bias', 'rmse_log', 'r_log')
kind = lambda k: 'null' if k == 'Null_10m' else ('ML' if k in ML_MAPS else 'physical')


def grid_sample(n):
    """About n cells on a square grid over the valid domain, random offset."""
    s = np.sqrt(valid.sum() / n); oi, oj = rng.uniform(0, s, 2)  #oi and oj define the offset
    I, J = np.meshgrid(np.arange(oi, h, s).astype(int), np.arange(oj, w, s).astype(int), indexing='ij')
    I, J = I.ravel(), J.ravel(); k = valid[I, J]
    return I[k], J[k]


def draw(design, n):
    if design == 'wells':                      # n distinct wells: clusters are (potentially) drawn often, as in practice
        k = rng.choice(len(wi), n, replace=False); return wi[k], wj[k]
    if design == 'random':
        k = rng.choice(len(vi), n, replace=False); return vi[k], vj[k]
    return grid_sample(n)


pairs = [(t, c) for t in maps for c in list(maps) + ['Null_10m'] if c != t]
cand = lambda c, T: maps[c] if c in maps else null_map(T)
out = {}
for tn, cn in pairs:
    T, C = maps[tn], cand(cn, maps[tn])
    out[f'{tn}|{cn}'] = {'truth_kind': kind(tn), 'cand_kind': kind(cn),
                         'both_fit_to_nwis': tn in FIT_TO_NWIS and cn in FIT_TO_NWIS,
                         'true': metrics(T[valid], C[valid]),  #metrics at all valid cells ('true' validation)
                         'wells_all': metrics(T[wi, wj], C[wi, wj]),  #metrics at all wells
                         'wells_declustered': metrics(T[ui, uj], C[ui, uj])}  #metrics at well cells


def score_sample(tag, i, j):
    """Append the metrics at cells (i, j) to every pair's list `tag` (same sites for all pairs)."""
    for tn, cn in pairs:
        T = maps[tn]; C = cand(cn, T); m = metrics(T[i, j], C[i, j])
        o = out[f'{tn}|{cn}'].setdefault(tag, {k: [] for k in KEYS})
        for k in KEYS:
            o[k].append(m[k])


for n in SAMPLE_SIZES:  #for each sample size, repeat R draws e.g. R=500 SAMPLE_SIZES=1000 means 500 draws of samples of size 1000. 
    for d in ('wells', 'random', 'grid'):
        for r in range(R):
            score_sample(f'{d}_{n}', *draw(d, n))
    print('n =', n, 'done', flush=True)
n_match = len(ucell)  #then do draws of the same number of cells as we have well cells. 
for r in range(R_MATCH):
    score_sample('random_match', *draw('random', n_match))
    score_sample('grid_match', *draw('grid', n_match))
out['_meta'] = {'n_match': int(n_match), 'n_wells': int(len(wi)), 'R': R, 'R_match': R_MATCH,
                'sample_sizes': SAMPLE_SIZES}
json.dump(out, open(WORK + 'results.json', 'w'))
for k in ('Zell2020|G3M', 'Zell2020|JanssenV3_ML', 'Ma2026_ML|Zell2020'):
    o = out[k]
    print(k, 'true', round(o['true']['rmse'], 1), 'wells', round(o['wells_all']['rmse'], 1),
          'random_1000', round(float(np.median(o['random_1000']['rmse'])), 1))
