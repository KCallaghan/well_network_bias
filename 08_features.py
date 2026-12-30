"""
08_features.py — Assemble the covariate stack per 5 km cell.

Run after 05_dem.py (all workers), 06_climate.py and 07_landcover.py.

  elev                 mean elevation (m)
  relief               SD of elevation within the cell (m), from ~370 m DEM pixels
  slope                mean slope (m/m)
  elev_above_min55km   elevation minus the lowest cell elevation in an 11 x 11-cell (~55 km)
                       window: a simple height above the nearby valley floor
  P, PET, AI, T, DEF, AET   climate (06_climate.py)
  lc_<group>           NLCD land-cover shares (07_landcover.py)
  x, y                 cell position (km; y increases northward), used only by the main_xy set of 17_robust.py

Output  WORK/feat.npz (float32 arrays). 10_domain.py adds 'ok' = the valid domain.
feat.npz contains the full stack of climate, land cover, and terrain covariates, as well as x and y coordinates.
"""
from config import WORK
from common import load_grid
import glob
import numpy as np
from scipy.ndimage import minimum_filter

G = load_grid(); h, w = G['zell'].shape
parts = sorted(glob.glob(WORK + 'dem_part*.npz'))
if not parts:
    raise SystemExit('no dem_part*.npz: run 05_dem.py first')
P = [np.load(f) for f in parts]
S, S2, N, SL = (sum(p[k] for p in P) for k in ('S', 'S2', 'N', 'SL'))
print(len(parts), 'DEM parts', flush=True)

el = np.where(N > 0, S / np.maximum(N, 1), np.nan)
sd = np.where(N > 0, np.sqrt(np.maximum(S2 / np.maximum(N, 1) - el ** 2, 0)), np.nan)
sl = np.where(N > 0, SL / np.maximum(N, 1), np.nan)
relmin = el - minimum_filter(np.where(np.isfinite(el), el, 9999), size=11)   # missing cells never the minimum

C = np.load(WORK + 'clim.npz'); L = np.load(WORK + 'landcover.npz')
yy, xx = np.mgrid[0:h, 0:w]
F = dict(elev=el, relief=sd, slope=sl, elev_above_min55km=relmin,
         **{k: C[k] for k in ('P', 'PET', 'AI', 'T', 'DEF', 'AET')},
         **{k: L[k] for k in L.files if k != 'lc_npix'},
         x=xx * 5.0, y=-yy * 5.0)
np.savez_compressed(WORK + 'feat.npz', **{k: np.asarray(a, 'f4') for k, a in F.items()})

ok = np.all([np.isfinite(a) for a in F.values()], 0) # gives a boolean mask identifying cells where every single covariate has a finite value.
print('cells with every covariate', int(ok.sum()))
for k, a in F.items():
    print(f'{k:20s}', np.round(np.percentile(a[ok], [5, 50, 95]), 3))
