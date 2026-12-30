"""
23_representation.py — How WELL is each piece of land represented by the wells? A continuous
measure, rather than the in/out split of the area of applicability (AOA).

Run after 12_ml_aoa.py (it reads DI.npy and the AOA threshold).

Two measures for every valid 5 km cell
  relative well density  P(well | x) / P(land | x): how much more (> 1) or less (< 1) common
        well cells are in this cell's conditions than the land itself is, x being the
        reweighting covariates (config.REWEIGHT_COVS: terrain, climate, land cover).
        1 = sampled in proportion to its area; 0.1 = ten times under-sampled.
        It is the inverse of the weight used in 15_real.py, but here evaluated on every land
        cell, not only on cells with wells. Same classifier as common.density_ratio (gradient
        boosting, well cells vs an equal number of random land cells, 5 folds): training cells
        get out-of-fold predictions, all other cells the mean of the five fold models.
        Clipped to 1/1000–1000.
  DI    the AOA dissimilarity index of 12_ml_aoa.py (distance in terrain, land-cover + climate space to the
        nearest well cell, scaled by the mean distance between well cells; the AOA is
        DI <= threshold). Continuous, but it only says how far the NEAREST well is in
        covariate space, so one well in an unusual setting counts that setting as covered.

Classes of relative well density (config-free, edit DENSITY_CLASSES below if needed)
  < 0.1 strongly under-sampled, 0.1–0.5 under, 0.5–2 about proportional, 2–10 over, > 10 strongly over

Outputs  WORK/representation.json   land and well-cell shares by density class and by DI class,
                                     DI by density class, and quantiles of both measures
         WORK/rel_density.npy       relative well density per cell (NaN outside the domain)
         FIGS/fig_representation    (a) map of relative well density, (b) map of DI,
                                     (c) share of land and of well cells in each density class
Runtime about 3 minutes.
"""
from config import WORK, REWEIGHT_COVS
from common import load_grid, load_features
from style import plt, save, lonlat_axes, FULL, SMALL
import json
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

DENSITY_CLASSES = [0.1, 0.5, 2, 10]
DENSITY_LABELS = ['< 0.1\nstrongly\nunder', '0.1–0.5\nunder', '0.5–2\nabout\nproportional',
                  '2–10\nover', '> 10\nstrongly\nover']
DI_BREAKS = [0.25, 0.5, 1.0]        # plus the AOA threshold, added below

G = load_grid(); F = load_features(); valid = G['valid']; h, w = valid.shape
X = np.stack([F[k] for k in REWEIGHT_COVS], -1)
ucell = np.unique(G['wi'] * w + G['wj']); ui, uj = ucell // w, ucell % w  #well cells
vi, vj = np.nonzero(valid)
rng = np.random.default_rng(0)
has_well = np.zeros((h, w), bool); has_well[ui, uj] = True

# --- Classifier: well cells (1) vs random land cells (0), 5 folds ---
k = rng.choice(len(vi), len(ui), replace=False)
Xt = np.vstack([X[ui, uj], X[vi[k], vj[k]]]); y = np.r_[np.ones(len(ui)), np.zeros(len(ui))]
oof = np.empty(len(y)); p_all = np.zeros(len(vi))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xt, y): #5-fold cross-validation
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xt[tr], y[tr])
    oof[te] = clf.predict_proba(Xt[te])[:, 1]  #predictions for cells that were not used to train the model
    p_all += clf.predict_proba(X[vi, vj])[:, 1] / 5  #average predicted probability from all 5 models for every valid land cell
auc = float(roc_auc_score(y, oof))
#convert classification probabilities into relative well density
P = np.full((h, w), np.nan); P[vi, vj] = p_all
land_idx = vi[k] * w + vj[k]; P.flat[land_idx] = oof[len(ui):]   # training land cells: out-of-fold
P[ui, uj] = oof[:len(ui)]                                   # well cells: out-of-fold; last, so cells in both samples match 1 / weight of 15_real.py. 
p = np.clip(P, 1e-3, 1 - 1e-3)
RD = p / (1 - p)                                            # relative well density
RD[~valid] = np.nan
np.save(WORK + 'rel_density.npy', RD.astype('f4'))

# --- Summaries ---
DI = np.load(WORK + 'DI.npy'); thr = json.load(open(WORK + 'ml_extra.json'))['aoa_threshold'] #load DI and AOA
rd, di, hw = RD[valid], DI[valid], has_well[valid]
dc = np.digitize(rd, DENSITY_CLASSES)
names = [l.replace('\n', ' ') for l in DENSITY_LABELS]
di_br = [x for x in DI_BREAKS if x < thr] + [thr]          # the last class is always 'outside the AOA'
dic = np.digitize(di, di_br)
di_names = ([f'DI < {di_br[0]:.2f}'] + [f'DI {a:.2f}–{b:.2f}' for a, b in zip(di_br[:-1], di_br[1:])]
            + [f'DI > {thr:.2f} (outside AOA)'])
q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
out = {'auc': auc, 'aoa_threshold': thr, 'density_classes': DENSITY_CLASSES, #get statistics by well-density classes
       'by_density_class': {n: {'land_frac': float((dc == i).mean()),
                                'well_cell_frac': float((dc[hw] == i).mean()),
                                'frac_of_class_with_wells': float(hw[dc == i].mean()) if (dc == i).any() else None,
                                'median_DI': float(np.nanmedian(di[dc == i])) if (dc == i).any() else None,
                                'frac_outside_aoa': float((di[dc == i] > thr).mean()) if (dc == i).any() else None}
                            for i, n in enumerate(names)},
       'by_DI_class': {n: {'land_frac': float((dic == i).mean()),
                           'median_rel_density': float(np.median(rd[dic == i])) if (dic == i).any() else None}
                       for i, n in enumerate(di_names)},
       'rel_density_quantiles_land': {str(a): float(np.quantile(rd, a)) for a in q},
       'DI_quantiles_land': {str(a): float(np.nanquantile(di, a)) for a in q},
       'DI_quantiles_no_well_cells': {str(a): float(np.nanquantile(di[~hw], a)) for a in q},
       'land_frac_under_2x': float((rd < 0.5).mean()), 'land_frac_under_10x': float((rd < 0.1).mean()),
       'land_frac_over_2x': float((rd > 2).mean()),
       'spearman_DI_vs_density': float(spearmanr(di, rd).statistic),
       'spearman_DI_vs_density_no_well_cells': float(spearmanr(di[~hw], rd[~hw]).statistic)}
json.dump(out, open(WORK + 'representation.json', 'w'), indent=1)

print(f'classifier AUC {auc:.3f};  AOA threshold {thr:.3f}')
print('relative well density class        land   well cells  cells with wells  median DI  outside AOA')
for n, v in out['by_density_class'].items():
    na = lambda z: float('nan') if z is None else z
    print(f"  {n:30s} {v['land_frac']:6.3f}   {v['well_cell_frac']:6.3f}       {na(v['frac_of_class_with_wells']):6.3f}"
          f"        {na(v['median_DI']):6.3f}    {na(v['frac_outside_aoa']):6.3f}")
print(f"land under-sampled > 2x: {out['land_frac_under_2x']:.3f};  > 10x: {out['land_frac_under_10x']:.3f};  "
      f"over-sampled > 2x: {out['land_frac_over_2x']:.3f}")
print('DI class                            land   median relative density')
for n, v in out['by_DI_class'].items():
    print(f"  {n:32s} {v['land_frac']:6.3f}   {float('nan') if v['median_rel_density'] is None else v['median_rel_density']:6.3f}")
print(f"rank correlation of DI with relative density: {out['spearman_DI_vs_density']:.2f} "
      f"(cells without wells: {out['spearman_DI_vs_density_no_well_cells']:.2f})")

# --- Figure ---
div = LinearSegmentedColormap.from_list('rd', ['#c0392b', '#f2b8a2', '#e6e6e6', '#9cc3e6', '#1f5fa8'])
bounds = [1e-3] + DENSITY_CLASSES + [1e3]
fig = plt.figure(figsize=(FULL, 5.2))
a0 = fig.add_axes([0.05, 0.53, 0.43, 0.42]); a1 = fig.add_axes([0.55, 0.53, 0.43, 0.42])
a2 = fig.add_axes([0.08, 0.12, 0.88, 0.25])
im0 = a0.imshow(RD, cmap=div, norm=BoundaryNorm(bounds, div.N), interpolation='nearest')
lonlat_axes(a0, G); a0.set_title('(a)', loc='left')
cb = fig.colorbar(im0, ax=a0, orientation='horizontal', fraction=0.05, pad=0.09, ticks=DENSITY_CLASSES)
cb.ax.set_xticklabels([f'{b:g}' for b in DENSITY_CLASSES]); cb.ax.tick_params(labelsize=SMALL)
cb.set_label('Relative well density', fontsize=SMALL)

seq = LinearSegmentedColormap.from_list('di', ['#f2f2f2', '#9cc3e6', '#2a6fb5', '#0b2c5c'])
seq.set_over('#f47230')                                   # every DI above the threshold
DIp = np.where(valid, DI, np.nan)
im1 = a1.imshow(DIp, cmap=seq, vmin=0, vmax=thr, interpolation='nearest')
lonlat_axes(a1, G); a1.set_title('(b)', loc='left')
cb1 = fig.colorbar(im1, ax=a1, orientation='horizontal', fraction=0.05, pad=0.09,
                   extend='max', extendfrac=0.2, extendrect=True, ticks=[0, thr])
cb1.ax.set_xticklabels(['0', f'{thr:.2f}']); cb1.ax.tick_params(labelsize=SMALL)
cb1.set_label('Dissimilarity index', fontsize=SMALL)

xs = np.arange(len(names)); bw = 0.38
land = [out['by_density_class'][n]['land_frac'] for n in names]
wells = [out['by_density_class'][n]['well_cell_frac'] for n in names]
cols = [div((i + 0.5) / len(names)) for i in range(len(names))]
keep = [i for i in range(len(names)) if land[i] > 0 or wells[i] > 0]      # leave out empty classes
land = [land[i] * 100 for i in keep]; wells = [wells[i] * 100 for i in keep]
cols = [cols[i] for i in keep]; xs = np.arange(len(keep))
b1 = a2.bar(xs - bw / 2 - 0.01, land, bw, color=cols, edgecolor='#555', linewidth=0.5)
b2 = a2.bar(xs + bw / 2 + 0.01, wells, bw, color='white', edgecolor='#555', linewidth=0.8, hatch='////',
            label='Share of well cells')
for bars in (b1, b2):
    for b in bars:
        v = b.get_height()
        a2.text(b.get_x() + b.get_width() / 2, v, f'{v:.0f}%' if v >= 1 else f'{v:.1f}%', ha='center',
                va='bottom', fontsize=SMALL, color='#222')
a2.set_xticks(xs, [DENSITY_LABELS[i] for i in keep]); a2.set_ylabel('Share (%)'); a2.set_ylim(0, max(land + wells) * 1.2)
from matplotlib.patches import Patch
a2.legend(handles=[Patch(facecolor='#cfcfcf', edgecolor='#555', linewidth=0.5, label='Share of land'),
                   Patch(facecolor='white', edgecolor='#555', hatch='////', label='Share of well cells')], loc='upper left'); a2.set_title('(c)', loc='left'); a2.set_xlabel('Relative well density')
save(fig, 'fig_representation')
