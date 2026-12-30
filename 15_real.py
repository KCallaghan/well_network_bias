"""
15_real.py — Real-data check: score the seven maps against observed long-term median depths,
first as wells are usually used, then reweighted so the wells represent the land.

Run after 10_domain.py.

Observations: each well's median of its filtered static readings (09_obs_wells.py),
non-confined wells in the valid domain. A map's value is that of the 5 km cell holding the well.

Four estimates for each map
  wellweighted   every well counts once
  declustered    median observation per cell, every cell counts once
  reweighted     declustered, each cell weighted by the density ratio P(land|x)/P(well|x)
                 from a classifier on config.REWEIGHT_COVS (terrain, climate, land cover);
                 see common.density_ratio. Weights capped at the 99th percentile.
  stratified     RMSE in each of 20 aridity x relief strata (config.AI_BREAKS, RELIEF_BREAKS),
                 combined with land-area weights; strata with < 30 well cells are left out
                 and their land share is reported as 'unvalidated_area_frac'
Observation sets
  ltm_all_notconfined (main), ltm_multi_notconfined (>= 2 readings), ltm_multi5_notconfined
  (>= 5), single_only_notconfined, ltm_since1990_notconfined (median of readings from 1990 on),
  ltm_unconfined_only (aquifer code U or N)
Also: how common single-reading wells are, overall and by stratum, decade and land cover;
and the share of land vs of well cells by dominant NLCD land-cover group.

Outputs  WORK/real_results.json
         WORK/weights_main.npz (cell weights of the main set, used by 16_native.py and 19_synthetic_reweight.py)
Runtime about 3 minutes.
"""
from config import WORK, REWEIGHT_COVS, UNCONFINED_CODES, LC_GROUPS, AI_BREAKS, RELIEF_BREAKS
from common import (load_grid, load_maps, load_features, load_obs_wells, metrics, density_ratio,
                    ess, weighted_median, strata)
import json
import numpy as np

G = load_grid(); F = load_features(); valid = G['valid']
maps = load_maps(G)
Xf = np.stack([F[k] for k in REWEIGHT_COVS], -1)
ab, rb, st = strata(F)
vi, vj = np.nonzero(valid)
rng = np.random.default_rng(0)
D = load_obs_wells('', valid); D90 = load_obs_wells('_since1990', valid) #the well dataset
FILT = json.load(open(WORK + 'obs_filters.json'))
out = {}


def analyse(D, tag):
    o = {'n_wells': int(len(D)), 'single_frac': float(D.single.mean()), 'median_n_read': float(D.n_read.median())}
    o['wellweighted'] = {m: metrics(D.wtd.values, M[D.ci, D.cj]) for m, M in maps.items()} #validate each map against the well data, at each well
    C = D.groupby(['ci', 'cj']).wtd.median().reset_index(); ci, cj, obs = C.ci.values, C.cj.values, C.wtd.values
    o['n_cells'] = int(len(C))
    o['declustered'] = {m: metrics(obs, M[ci, cj]) for m, M in maps.items()} #validate at each well cell
    k = rng.choice(len(vi), len(C), replace=False) #random sample of land cells, same number as we have well cells
    wt, auc = density_ratio(Xf[ci, cj], Xf[vi[k], vj[k]]) # get weights based on well density ratio relative to covariates
    o.update(classifier_auc=auc, ess=ess(wt), w_cap=float(wt.max()))
    o['reweighted'] = {m: metrics(obs, M[ci, cj], wt) for m, M in maps.items()} #validation weighted according to well density analysis
    if tag == 'ltm_all_notconfined':
        np.savez(WORK + 'weights_main.npz', ci=ci, cj=cj, w=wt)
    o['obs_median'] = dict(wells=float(D.wtd.median()), declustered=float(np.median(obs)),
                           reweighted=weighted_median(obs, wt))
    sc, sa = st[ci, cj], st[valid]; rec_all = {}; unval = 0.
    for s in np.unique(sa):
        af = float((sa == s).mean()); m_ = sc == s; rec = {'area_frac': af, 'n_cells': int(m_.sum())}
        if m_.sum() >= 30: #Get RMSE and other metrics in each relief and aridity stratum
            rec.update({m: metrics(obs[m_], M[ci[m_], cj[m_]])['rmse'] for m, M in maps.items()})
            rec['obs_median'] = float(np.median(obs[m_]))
        else:
            unval += af
        rec_all[int(s)] = rec
    o['strata'] = rec_all; o['unvalidated_area_frac'] = unval
    o['stratified'] = {m: float(np.sqrt(sum(v['area_frac'] * v[m] ** 2 for v in rec_all.values() if m in v) /
                                        sum(v['area_frac'] for v in rec_all.values() if m in v))) for m in maps}
    out[tag] = o
    print(f"{tag}: wells {len(D)}, cells {len(C)}, AUC {auc:.3f}, ESS {o['ess']:.0f}, unvalidated {unval:.3f}")
    for m in maps:
        print(f"  {m:16s} well {o['wellweighted'][m]['rmse']:6.1f}  decl {o['declustered'][m]['rmse']:6.1f}  "
              f"rew {o['reweighted'][m]['rmse']:6.1f}  strat {o['stratified'][m]:6.1f}", flush=True)


sets = {'ltm_all_notconfined': D, 'ltm_multi_notconfined': D[D.n_read >= 2],
        'ltm_multi5_notconfined': D[D.n_read >= 5], 'single_only_notconfined': D[D.single],
        'ltm_since1990_notconfined': D90, 'ltm_unconfined_only': D[D.aqfr_type_cd.isin(UNCONFINED_CODES)]}
for tag, X in sets.items():
    analyse(X, tag)

# Single-reading wells: how common, and where
out['obs_filters'] = FILT
out['n_wells_notconfined'] = int(len(D)); out['single_frac_notconfined'] = float(D.single.mean())
out['n_read_quantiles'] = {str(q): float(D.n_read.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)}
out['frac_ge5'] = float((D.n_read >= 5).mean()); out['frac_ge10'] = float((D.n_read >= 10).mean())
out['frac_ge20'] = float((D.n_read >= 20).mean())
s1 = D.single.values; a_, r_, s_ = ab[D.ci, D.cj], rb[D.ci, D.cj], st[D.ci, D.cj]
out['single_frac_by_stratum'] = {int(s): dict(n=int((s_ == s).sum()), single_frac=float(s1[s_ == s].mean())) for s in np.unique(s_)}
labels = lambda br: [f'<{br[0]}'] + [f'{a}–{b}' for a, b in zip(br[:-1], br[1:])] + [f'>{br[-1]}']
out['single_frac_by_aridity'] = {l: float(s1[a_ == k].mean()) for k, l in enumerate(labels(AI_BREAKS)) if (a_ == k).any()}
out['single_frac_by_relief_m'] = {l: float(s1[r_ == k].mean()) for k, l in enumerate(labels(RELIEF_BREAKS)) if (r_ == k).any()}
out['single_frac_by_last_decade'] = {int(k): dict(n=int(v.size), single_frac=float(v.mean()))
                                     for k, v in D.single.groupby(D['last'] // 10 * 10) if v.size > 1000}

# Land cover: dominant NLCD group per cell, land vs well cells
LCS = np.stack([F['lc_' + g] for g in LC_GROUPS], -1); dom = np.argmax(LCS, -1)
C = D.groupby(['ci', 'cj']).size().reset_index(); ci, cj = C.ci.values, C.cj.values
dw = dom[D.ci, D.cj]
out['landcover'] = {
    'dominant_area_frac': {g: float((dom[valid] == k).mean()) for k, g in enumerate(LC_GROUPS)},
    'dominant_wellcell_frac': {g: float((dom[ci, cj] == k).mean()) for k, g in enumerate(LC_GROUPS)},
    'mean_share_land': {g: float(LCS[valid][:, k].mean()) for k, g in enumerate(LC_GROUPS)},
    'mean_share_wellcells': {g: float(LCS[ci, cj, k].mean()) for k, g in enumerate(LC_GROUPS)},
    'single_frac_by_dominant': {g: float(s1[dw == k].mean()) for k, g in enumerate(LC_GROUPS) if (dw == k).sum() >= 100}}
for g in LC_GROUPS:
    print(f"  {g:10s} land {out['landcover']['dominant_area_frac'][g]:.3f}  well cells {out['landcover']['dominant_wellcell_frac'][g]:.3f}")
json.dump(out, open(WORK + 'real_results.json', 'w'), indent=1)
