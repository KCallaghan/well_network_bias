"""
17_robust.py — How robust is the reweighting result of 15_real.py?

Run after 15_real.py (checks that the main weights match). Observations: 
long-term medians of the non-confined wells, one median per 5 km cell 
(as 'declustered' in 15_real.py).

1. Covariate sets (config.py): main = terrain + climate + land cover; no_landcover; climate;
   terrain; landcover; main_xy (main plus position).
2. Weighting methods: hgb (gradient-boosting density ratio, the main method) and logit
   (logistic regression with squared terms), capped at the 99th percentile (main set also
   95th and no cap); kmeans50 (post-stratification on 50 k-means clusters of the
   covariates: weight = cluster share of land / cluster share of well cells); strat20
   (post-stratification on the 20 aridity x relief strata).
3. Uncertainty: spatial block bootstrap. 200 km blocks of cells resampled with replacement
   (config.N_BOOT replicates), main weights held fixed: 95% intervals for well-weighted,
   declustered and reweighted RMSE and for the reweighted / well-weighted ratio, and how
   often the full ranking and each map's rank are kept.

Output  WORK/robust_results.json
Runtime about 5 minutes.
"""
from config import (WORK, REWEIGHT_COVS, TERRAIN, CLIMATE, LANDCOVER, BLOCK_CELLS, N_BOOT)
from common import load_grid, load_maps, load_features, load_obs_wells, rmse, density_ratio, ess, strata
import json
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans

G = load_grid(); F = load_features(); valid = G['valid']
maps = load_maps(G)
D = load_obs_wells('', valid)
C = D.groupby(['ci', 'cj']).wtd.median().reset_index()
ci, cj, obs = C.ci.values, C.cj.values, C.wtd.values  #declustered observations
P = {m: M[ci, cj] for m, M in maps.items()}           #WTDs at well cells
vi, vj = np.nonzero(valid)
rng = np.random.default_rng(0)
SKEWED = {'relief', 'slope', 'elev_above_min55km'}
SETS = {'main': REWEIGHT_COVS, 'no_landcover': TERRAIN + CLIMATE, 'climate': CLIMATE, 'terrain': TERRAIN,
        'landcover': LANDCOVER, 'main_xy': REWEIGHT_COVS + ['x', 'y']}


def feats(names, i, j):
    """Covariates at cells (i, j); skewed terrain variables log-transformed (matters for logit, k-means)."""
    return np.stack([np.log10(F[k][i, j] + 1e-3) if k in SKEWED else F[k][i, j] for k in names], -1).astype('f8')

def raw(names, i, j):
    """Covariates at cells (i, j) without transforms, exactly as 15_real.py gives them to the hgb classifier."""
    return np.stack([F[k][i, j] for k in names], -1)


def poststrat(lab_cells, lab_land): #weight each well cell based on its category
    land = pd.Series(lab_land).value_counts(normalize=True); cell = pd.Series(lab_cells).value_counts(normalize=True)
    return land.reindex(lab_cells).values / cell.reindex(lab_cells).values


score = lambda wt: {m: rmse(obs, P[m], wt) for m in maps}
rank = lambda sc: sorted(sc, key=sc.get)
well_w = {m: rmse(D.wtd.values, M[D.ci, D.cj]) for m, M in maps.items()} #well-weighted baseline
decl = score(None)                                                       #declustered baseline
out = {'n_wells': int(len(D)), 'n_cells': int(len(C)), 'well_weighted': well_w, 'declustered': decl,
       'rank_well_weighted': rank(well_w), 'configs': {}}


def record(tag, wt):
    sc = score(wt); r = {m: sc[m] / well_w[m] for m in maps}
    out['configs'][tag] = dict(rmse=sc, ratio_vs_well=r, ratio_vs_decl={m: sc[m] / decl[m] for m in maps},
                               rank=rank(sc), ess=ess(wt))
    print(f'{tag:26s} ESS {ess(wt):8.0f}  ratio {min(r.values()):.2f}–{max(r.values()):.2f}  {rank(sc)}', flush=True)
    return wt

# One random land sample for every configuration: the first draw from seed 0, the same as the main set of 15_real.py
k = rng.choice(len(vi), len(C), replace=False)
for sname, names in SETS.items():
    for kind in ('hgb', 'logit'): #for each predictor set, test hgb and logit methods
        for cap in ((0.95, 0.99, None) if (sname, kind) == ('main', 'hgb') else (0.99,)):
            X = raw if kind == 'hgb' else feats
            wt, _ = density_ratio(X(names, ci, cj), X(names, vi[k], vj[k]), kind, cap)
            record(f'{kind}|{sname}|cap{cap}', wt)
            if (sname, kind, cap) == ('main', 'hgb', 0.99):
                main_wt = wt
                W15 = np.load(WORK + 'weights_main.npz')   # must be the weights of 15_real.py
                if not (np.array_equal(W15['ci'], ci) and np.array_equal(W15['cj'], cj) and np.allclose(W15['w'], wt)):
                    raise SystemExit('main weights differ from weights_main.npz: rerun 15_real.py, then this script')
    Zl = feats(names, vi, vj); sc_ = StandardScaler().fit(Zl)
    km = MiniBatchKMeans(50, random_state=0, n_init=3).fit(sc_.transform(Zl)) #k-means post-stratification - testing a different approach to reweighting. Instead of estimating a density ratio, here we cluster the domain into 50 environmental groups based on the predictors, and assign wells to those groups. 
    record(f'kmeans50|{sname}', poststrat(km.predict(sc_.transform(feats(names, ci, cj))), km.labels_))
st = strata(F)[2]
record('strat20|aridity_x_relief', poststrat(st[ci, cj], st[vi, vj]))

allr = [v for c in out['configs'].values() for v in c['ratio_vs_well'].values()]
out['ratio_range_all_configs'] = [float(min(allr)), float(max(allr))]
out['rank_by_config'] = {t: c['rank'] for t, c in out['configs'].items()}

# Spatial block bootstrap, main weights fixed
blk_cell = (ci // BLOCK_CELLS) * 10000 + cj // BLOCK_CELLS
ub, cell_blk = np.unique(blk_cell, return_inverse=True)
cell_index = pd.Series(np.arange(len(C)), index=pd.MultiIndex.from_arrays([ci, cj]))
well_blk = cell_blk[cell_index.reindex(pd.MultiIndex.from_arrays([D.ci.values, D.cj.values])).values]
cells_in = [np.nonzero(cell_blk == b)[0] for b in range(len(ub))]
wells_in = [np.nonzero(well_blk == b)[0] for b in range(len(ub))]
Pw = {m: M[D.ci.values, D.cj.values] for m, M in maps.items()}; ow = D.wtd.values
boot = {k: {m: [] for m in maps} for k in ('well', 'decl', 'rew', 'ratio', 'ratio_decl')}
rank_point = rank(score(main_wt)); same = 0; rank_counts = {m: {} for m in maps}
for b in range(N_BOOT):
    pick = rng.integers(0, len(ub), len(ub))
    idx = np.concatenate([cells_in[p] for p in pick]); widx = np.concatenate([wells_in[p] for p in pick])
    sc_b = {}
    for m in maps:
        a = rmse(ow[widx], Pw[m][widx]); r_ = rmse(obs[idx], P[m][idx], main_wt[idx])
        boot['well'][m].append(a); boot['decl'][m].append(rmse(obs[idx], P[m][idx]))
        boot['ratio_decl'][m].append(r_ / boot['decl'][m][-1])
        boot['rew'][m].append(r_); boot['ratio'][m].append(r_ / a); sc_b[m] = r_
    rk = rank(sc_b); same += rk == rank_point
    for n, m in enumerate(rk):
        rank_counts[m][n + 1] = rank_counts[m].get(n + 1, 0) + 1
q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] #bootstrap confidence intervals
#check to see when rankings are correct across the bootstrap:
out['bootstrap'] = {k: {m: q(v) for m, v in d.items()} for k, d in boot.items()}
out['bootstrap_full_rank_same_frac'] = same / N_BOOT
out['bootstrap_rank_counts'] = rank_counts
print('bootstrap ratio 95% CI', {m: [round(x, 2) for x in out['bootstrap']['ratio'][m]] for m in maps})
print('full ranking kept in', same / N_BOOT, 'of replicates')
json.dump(out, open(WORK + 'robust_results.json', 'w'), indent=1)
