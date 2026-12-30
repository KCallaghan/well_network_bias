"""
19_synthetic_reweight.py — Does reweighting the wells recover the TRUE error in the
synthetic-truth experiment?

Run after 15_real.py (it reuses the main weights) and 11_synthetic.py (for comparison).

In the real-data check (15_real.py) the wells are reweighted so that they represent the
land, and every map's RMSE rises. There the true error is unknown, so we cannot tell
whether the reweighted number is right. Here it is known: each map in turn plays the
truth, as in 11_synthetic.py, and the other maps and the 10 m null are scored at the
well cells with the same corrections used on real data. Each correction is good if it
lands near the true RMSE over all land and puts the candidates in the true order.

The weights depend only on where the wells are (covariates), never on the truth, so one
set of weights serves every truth, exactly as with real data.

Scores for every Truth|Candidate pair (metrics: rmse, bias, rmse_log; see common.py)
  true           over every valid cell
  wells_all      at every well (a cell with many wells counts many times)
  declustered    one value per well cell
  rew_<set>      declustered, each cell weighted by the density ratio P(land|x)/P(well|x)
                 (common.density_ratio, gradient boosting, capped at the 99th percentile)
                 sets: main (terrain + climate + land cover; the weights of 15_real.py,
                 read from weights_main.npz), terrain, climate, landcover
  strat20        RMSE in each aridity x relief stratum, combined by land area; strata with
                 fewer than 30 well cells are left out (as in 15_real.py)
Per truth: the candidate order under each estimate, whether it matches the true order
exactly, and whether the truly best candidate comes first.

Output  WORK/synthetic_reweight.json
Runtime about 5 minutes (three extra classifier fits).
"""
from config import WORK, REWEIGHT_COVS, TERRAIN, CLIMATE, LANDCOVER
from common import load_grid, load_maps, load_features, null_map, metrics, density_ratio, ess, strata
import json
import os
import numpy as np
import pandas as pd

G = load_grid(); F = load_features(); valid = G['valid']; h, w = valid.shape
maps = load_maps(G)
wi, wj = G['wi'], G['wj']                                   # synthetic wells = filtered observation wells
ucell = np.unique(wi * w + wj); ui, uj = ucell // w, ucell % w  #well cells
vi, vj = np.nonzero(valid)
rng = np.random.default_rng(0)
KEYS = ('rmse', 'bias', 'rmse_log')
SETS = {'main': REWEIGHT_COVS, 'terrain': TERRAIN, 'climate': CLIMATE, 'landcover': LANDCOVER}


def fit_weights(names):
    """Density-ratio weights for the well cells, as in 15_real.py, on covariates `names`."""
    X = np.stack([F[k] for k in names], -1)
    k = rng.choice(len(vi), len(ui), replace=False)
    wt, auc = density_ratio(X[ui, uj], X[vi[k], vj[k]])
    return wt, auc


# Weights. The main set is read from 15_real.py, so the synthetic and real checks use
# identical weights; it is refitted only if that file is missing or covers other cells.
weights, info = {}, {}
fn = WORK + 'weights_main.npz'
if os.path.exists(fn):
    Wm = np.load(fn)
    s = pd.Series(Wm['w'], index=Wm['ci'] * w + Wm['cj'])
    wt = s.reindex(ucell).values
    if np.isfinite(wt).all():
        weights['main'] = wt; info['main'] = {'source': 'weights_main.npz (15_real.py)'}
    else:
        print(f'weights_main.npz misses {np.isnan(wt).sum()} well cells; refitting the main weights')
for name, names in SETS.items():
    if name not in weights:
        wt, auc = fit_weights(names)
        weights[name] = wt; info[name] = {'source': 'fitted here', 'auc': auc}
    info[name]['ess'] = ess(weights[name])
    print(f"weights {name:10s} ESS {info[name]['ess']:8.0f}  ({info[name]['source']})", flush=True)

# Strata for the stratified estimate
st = strata(F)[2]
sc, sa = st[ui, uj], st[valid]
strat_used = [(s, float((sa == s).mean()), sc == s) for s in np.unique(sa) if (sc == s).sum() >= 30]
unvalidated = 1 - sum(a for _, a, _ in strat_used)


def stratified(T, C):
    """Land-area-weighted RMSE over strata with at least 30 well cells; bias the same way."""
    a = np.array([x[1] for x in strat_used]); a = a / a.sum()
    mse = np.array([np.mean((C[ui[m], uj[m]] - T[ui[m], uj[m]]) ** 2) for _, _, m in strat_used])
    bia = np.array([np.mean(C[ui[m], uj[m]] - T[ui[m], uj[m]]) for _, _, m in strat_used])
    return {'rmse': float(np.sqrt(np.sum(a * mse))), 'bias': float(np.sum(a * bia))}


pick = lambda m: {k: m[k] for k in KEYS if k in m}
pairs = [(t, c) for t in maps for c in list(maps) + ['Null_10m'] if c != t] #get each truth-candidate pair
cand = lambda c, T: maps[c] if c in maps else null_map(T)
EST = ['wells_all', 'declustered'] + [f'rew_{s}' for s in SETS] + ['strat20']
out = {'_meta': {'n_wells': int(len(wi)), 'n_well_cells': int(len(ui)), 'weights': info,
                 'strat20_unvalidated_area_frac': unvalidated}}
for tn, cn in pairs:
    T, C = maps[tn], cand(cn, maps[tn])
    t, c = T[ui, uj], C[ui, uj]
    o = {'true': pick(metrics(T[valid], C[valid])),
         'wells_all': pick(metrics(T[wi, wj], C[wi, wj])),
         'declustered': pick(metrics(t, c)),
         'strat20': stratified(T, C)}
    for s in SETS:
        o[f'rew_{s}'] = pick(metrics(t, c, weights[s]))
    out[f'{tn}|{cn}'] = o

# Summary: estimate / true RMSE over all pairs, and rankings per truth
summary = {}
for e in EST:
    r = np.array([out[f'{t}|{c}'][e]['rmse'] / out[f'{t}|{c}']['true']['rmse'] for t, c in pairs])
    summary[e] = {'rmse_ratio_min': float(r.min()), 'rmse_ratio_median': float(np.median(r)),
                  'rmse_ratio_max': float(r.max()),
                  'mean_abs_log2_error': float(np.mean(np.abs(np.log2(r))))}   # 0 = exact
out['summary_rmse_vs_true'] = summary

ranks = {}
for tn in maps:
    cs = [c for t, c in pairs if t == tn]
    order = lambda e: sorted(cs, key=lambda c: out[f'{tn}|{c}'][e]['rmse'])
    true_order = order('true')
    ranks[tn] = {'true': true_order}
    for e in EST:
        o_ = order(e)
        ranks[tn][e] = {'order': o_, 'exact': o_ == true_order, 'best_first': o_[0] == true_order[0]}
out['rankings'] = ranks
out['ranking_summary'] = {e: {'exact': int(sum(ranks[t][e]['exact'] for t in maps)),
                              'best_first': int(sum(ranks[t][e]['best_first'] for t in maps)),
                              'of': len(maps)} for e in EST}
json.dump(out, open(WORK + 'synthetic_reweight.json', 'w'), indent=1)

print(f"\n{len(pairs)} pairs, {len(ui)} well cells; strata left out: {unvalidated:.3f} of land")
print('estimate / true RMSE      min  median   max   mean|log2|   rank exact  best first')
for e in EST:
    s, rk = summary[e], out['ranking_summary'][e]
    print(f"  {e:20s} {s['rmse_ratio_min']:6.2f} {s['rmse_ratio_median']:6.2f} {s['rmse_ratio_max']:6.2f}"
          f"   {s['mean_abs_log2_error']:6.3f}       {rk['exact']}/{rk['of']}        {rk['best_first']}/{rk['of']}")
for ex in ('Zell2020|G3M', 'Zell2020|JanssenV3_ML', 'Ma2026_ML|Zell2020'):
    if ex in out:
        o = out[ex]
        print(f"  {ex:24s} true {o['true']['rmse']:5.1f}  wells {o['wells_all']['rmse']:5.1f}  "
              f"decl {o['declustered']['rmse']:5.1f}  rew {o['rew_main']['rmse']:5.1f}  strat {o['strat20']['rmse']:5.1f}")
