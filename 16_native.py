"""
16_native.py — Validate every map against the observation wells at its NATIVE resolution.

Run after 15_real.py (uses its cell weights).

Each non-confined observation well (long-term median) is compared with the native pixel
that holds it, for all seven maps: Zell 250 m, Fan 2017 30", WTM 30", Janssen V3 15",
Ma 1" (~30 m), G³M and Reinecke 5'. Open-water pixels are missing in the fine maps (same
mask as the gridded runs; for Ma, the 30 m NLCD pixel at the well). Only wells where every
map has a land value are kept, so all maps are scored on the same wells.

Scores
  wellweighted   every well counts once
  declustered    one value per native pixel of that map (median of its wells), so the
                 number of units differs between maps
  reweighted     each well gets its 5 km cell's weight from 15_real.py, split equally
                 among the kept wells in that cell
  at_5km         the same wells against the 5 km maps, well-weighted
plus rankings (best to worst) for each.

Finer maps can resolve the valleys and ridges that wells sit in, so part of a native-
resolution advantage is real skill, not only sampling.

Inputs   ltm_wells.pkl, weights_main.npz, grid.npz, nlcd_water.tif, the native map files
Output   WORK/native_results.json
Runtime about 10 minutes (reading every map once); memory ~4 GB.
"""
from config import WORK, MA
from common import load_grid, load_maps, load_obs_wells, metrics
from readers import read_zell, read_fan2017, read_wtm, read_janssen, read_reinecke, read_g3m
from water import mask_water, WATER_TIF
import numpy as np, pandas as pd, json, rasterio
from pyproj import Transformer

#load the grid and observations
G = load_grid()
D = load_obs_wells('', G['valid'])
lon, lat = D.lon.values, D.lat.values
print('wells', len(D), flush=True)


def sample(a, t, crs): #sample a raster at each well's location
    """Value of the pixel holding each well, and a pixel id (for declustering)."""
    if getattr(crs, 'is_geographic', False) or str(crs) == 'EPSG:4326':
        x, y = lon, lat
    else:
        x, y = Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(lon, lat) #transform wells into the raster's coordinate system
    c, r = ~t * (np.asarray(x), np.asarray(y))
    c = np.floor(c).astype(np.int64); r = np.floor(r).astype(np.int64) #convert coordinates to pixel indices
    ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
    v = np.full(len(lon), np.nan, 'f4'); v[ok] = a[r[ok], c[ok]]
    return v, np.where(ok, r * a.shape[1] + c, -1) #return the WTD value and pixel index

#call the sample function on all of the maps
vals, pix = {}, {}
fine = {'Zell2020': read_zell, 'Fan2017': read_fan2017, 'WTM2025': read_wtm, 'JanssenV3_ML': read_janssen}
coarse = {'Reinecke2024ens': read_reinecke, 'G3M': read_g3m}
for name, fn in {**fine, **coarse}.items():
    a, t, c = fn()
    if name in fine:
        a = mask_water(a, t, c)
    vals[name], pix[name] = sample(a, t, c)
    del a
    print(name, 'sampled', np.isfinite(vals[name]).mean().round(4), flush=True)

# Ma: read point values straight from the 1" file (in file order, which keeps reads local).
with rasterio.open(MA) as r:
    tr = Transformer.from_crs('EPSG:4326', r.crs, always_xy=True)
    x, y = tr.transform(lon, lat)
    order = np.lexsort((x, -np.asarray(y)))                       # north to south, west to east
    v = np.array([s[0] for s in r.sample(zip(np.asarray(x)[order], np.asarray(y)[order]))], 'f8')
    if r.nodata is not None:
        v[v == r.nodata] = np.nan
    v[np.abs(v) > 1e30] = np.nan
    vm = np.empty_like(v); vm[order] = v
    c_, r_ = ~r.transform * (np.asarray(x), np.asarray(y))
    c_, r_ = np.floor(c_).astype(np.int64), np.floor(r_).astype(np.int64)
    inside = (c_ >= 0) & (c_ < r.width) & (r_ >= 0) & (r_ < r.height)
    vm[~inside] = np.nan                                          # outside the file: no value
    pix['Ma2026_ML'] = np.where(inside, r_ * r.width + c_, -1)
with rasterio.open(WATER_TIF) as wsrc:                             # NLCD water at the well (30 m)
    xw, yw = Transformer.from_crs('EPSG:4326', wsrc.crs, always_xy=True).transform(lon, lat)
    wv = np.array([s[0] for s in wsrc.sample(zip(xw, yw))])
vm[wv == 1] = np.nan
vals['Ma2026_ML'] = vm.astype('f4')
print('Ma2026_ML sampled', np.isfinite(vm).mean().round(4), flush=True)

# --- Common set of wells: every map has a land value ---
keep = np.all([np.isfinite(v) for v in vals.values()], 0)
print('wells with all maps', int(keep.sum()), 'of', len(keep), flush=True)
obs = D.wtd.values[keep]
vals = {k: v[keep] for k, v in vals.items()}; pix = {k: p[keep] for k, p in pix.items()}
ci, cj = D.ci.values[keep], D.cj.values[keep]

# Reweighting: 5 km cell weight from 15_real.py, split among the kept wells in that cell.
Wm = np.load(WORK + 'weights_main.npz')
wcell = pd.Series(Wm['w'], index=pd.MultiIndex.from_arrays([Wm['ci'], Wm['cj']]))
cellkey = pd.MultiIndex.from_arrays([ci, cj])
wt = wcell.reindex(cellkey).values
nper = pd.Series(1, index=cellkey).groupby(level=[0, 1]).transform('size').values
wt = wt / nper
hasw = np.isfinite(wt)

g5 = load_maps(G) #maps at the 5 km common resolution

out = {'n_wells': int(len(keep)), 'n_wells_common': int(keep.sum()), 'n_wells_weighted': int(hasw.sum()),
       'wellweighted': {}, 'declustered': {}, 'reweighted': {}, 'at_5km': {}, 'n_native_pixels': {}}
for m, v in vals.items():
    out['wellweighted'][m] = metrics(obs, v)
    g = pd.DataFrame({'p': pix[m], 'o': obs, 'v': v}).groupby('p').agg(o=('o', 'median'), v=('v', 'first'))
    out['declustered'][m] = metrics(g.o.values, g.v.values); out['n_native_pixels'][m] = int(len(g))
    out['reweighted'][m] = metrics(obs[hasw], v[hasw], wt[hasw])
    out['at_5km'][m] = metrics(obs, g5[m][ci, cj])
for k in ('wellweighted', 'declustered', 'reweighted', 'at_5km'):
    out['rank_' + k] = sorted(vals, key=lambda m: out[k][m]['rmse'])
    print(k, [(m, round(out[k][m]['rmse'], 1)) for m in out['rank_' + k]], flush=True)
json.dump(out, open(WORK + 'native_results.json', 'w'), indent=1)
