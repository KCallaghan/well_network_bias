"""
12_ml_aoa.py — Area of applicability (AOA) of a well-trained model, and how the real ML maps
(Ma 2026, Janssen V3) behave where there are no wells.

1. AOA (simplified from Meyer & Pebesma 2021): distance of every cell, in standardized
   terrain, land-cover + climate space (config.AOA_PREDICTORS; relief, slope and height above the
   valley floor log-transformed), to the nearest well cell, divided by the mean distance
   between well cells. Cells beyond the 95th percentile of the well cells' own
   nearest-neighbour distance are outside the AOA.
2. Each real map's distribution in well cells vs cells without wells.
3. Each ML map against each physical map in three classes: well cells / no wells, inside
   AOA / no wells, outside AOA (where the maps diverge; no map is truth here).
4. The same for pairs of physical maps, as a baseline for 3.

Outputs  WORK/ml_extra.json, WORK/DI.npy (dissimilarity index per cell)
Runtime a few minutes.
"""
from config import WORK, PHYSICAL_MAPS, ML_MAPS, AOA_PREDICTORS
from common import load_grid, load_maps, load_features, slog, rmse
import json
import numpy as np
from scipy.spatial import cKDTree

G = load_grid(); F = load_features(); valid = G['valid']; h, w = valid.shape
maps = load_maps(G)
SKEWED = {'relief', 'slope', 'elev_above_min55km'}
X = np.stack([np.log10(F[k] + 1e-3) if k in SKEWED else F[k] for k in AOA_PREDICTORS], -1).astype('f8')
Z = (X - X[valid].mean(0)) / X[valid].std(0) #standardize predictors: subtract the mean, divide by the standard deviation.
wi, wj = G['wi'], G['wj']  #well locations
count = np.zeros((h, w)); np.add.at(count, (wi, wj), 1)
uc = np.unique(wi * w + wj); ui, uj = uc // w, uc % w  #unique well cells
out = {}

# 1. AOA
tree = cKDTree(Z[ui, uj])  #build a tree using the predictor values at the unique well cells
sub = np.random.default_rng(0).choice(len(ui), min(3000, len(ui)), replace=False)
from scipy.spatial.distance import pdist
dbar = pdist(Z[ui[sub], uj[sub]]).mean()   # mean distance (in environmental predictor space) between well cells (3,000 random ones)

#here we define the threshold as the 95th percentile of the distance (in environmental predictor
#space) between a given well cell and its nearest neighbour. 
thr = np.quantile(tree.query(Z[ui, uj], k=2)[0][:, 1] / dbar, 0.95)
#Calculate the distance for every valid land cell:
DI = np.full((h, w), np.nan, 'f4'); DI[valid] = tree.query(Z[valid], k=1)[0] / dbar
out['aoa_threshold'] = float(thr); out['frac_land_outside_aoa'] = float((DI[valid] > thr).mean())
np.save(WORK + 'DI.npy', DI)
cls = {'well cells': valid & (count > 0), #classify the domain by what is and is not within the area of applicability
       'no wells, inside AOA': valid & (count == 0) & (DI <= thr),
       'no wells, outside AOA': valid & (count == 0) & (DI > thr)}
out['class_land_frac'] = {c: float(m.sum() / valid.sum()) for c, m in cls.items()}

# 2. distributions
# these help to establish whether a given map's predictions are spatially distributed differently
# between well cells and cells that do not have wells.
s = count[valid] > 0
for k, M in maps.items():
    a = M[valid]
    out[f'dist_{k}'] = dict(median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                            frac_gt50=float((a > 50).mean()), frac_gt100=float((a > 100).mean()),
                            median_wellcells=float(np.median(a[s])), median_nowell=float(np.median(a[~s])),
                            p90_nowell=float(np.percentile(a[~s], 90)))
    out[f'median_by_class_{k}'] = {c: float(np.median(M[m])) for c, m in cls.items()}


def agree(a, b, m):
    t, p = maps[a][m], maps[b][m]
    return dict(rmse=rmse(t, p), bias=float(np.mean(p - t)), rmse_log=rmse(slog(t), slog(p)),
                median_a=float(np.median(t)), median_b=float(np.median(p)))


# 3-4. agreement by class
pairs = [(p, ml) for ml in ML_MAPS for p in PHYSICAL_MAPS]
pairs += [(a, b) for n, a in enumerate(PHYSICAL_MAPS) for b in list(PHYSICAL_MAPS)[n + 1:]]
pairs += [tuple(ML_MAPS)]
for a, b in pairs:
    for c, m in cls.items():
        out[f'agree_{b}_vs_{a}|{c}'] = agree(a, b, m)

json.dump(out, open(WORK + 'ml_extra.json', 'w'), indent=1)
print('outside AOA', round(out['frac_land_outside_aoa'], 3), out['class_land_frac'])
