"""
10_domain.py — The one valid domain shared by every 5 km analysis, and the wells in it.

Run after 03_maps_5km.py, 04_ma.py (all workers), 08_features.py and 09_obs_wells.py.

1. Combines the Ma worker parts into the 'ma' map (mean of the land pixels in each cell).
2. valid = cells where all seven maps and every covariate in feat.npz have a value.
3. Places the observation wells in 5 km cells and keeps those in valid cells.
4. The synthetic-test wells are the non-confined wells (aquifer code not in
   config.CONFINED_CODES), one entry per well, so a cell with 50 wells counts 50 times.

Outputs
  WORK/grid.npz gains: ma, valid, and the synthetic-test wells wi, wj (row, column),
                       wdepth (well depth, m; NaN if not reported), aq (aquifer code)
  WORK/feat.npz gains 'ok' (= valid)
  WORK/ltm_wells.pkl, ltm_wells_since1990.pkl, ltm_wells_since2000.pkl: the observation-well
                       tables of 09 with 5 km cell (ci, cj) and 'single' (one reading), valid
                       cells only, all aquifer types
  WORK/domain_summary.json: cells removed by each layer, well counts
"""
from config import WORK, ALL_MAPS, CONFINED_CODES
from common import load_grid, load_features
import glob, json
import numpy as np, pandas as pd, rasterio
from pyproj import Transformer
from rasterio.crs import CRS

G = load_grid(); F = load_features(); F.pop('ok', None)
h, w = G['zell'].shape

#combine all parts of the Ma grid
parts = sorted(glob.glob(WORK + 'ma_part*.npz'))
if not parts:
    raise SystemExit('no ma_part*.npz: run 04_ma.py first')
P = [np.load(f) for f in parts]
S = sum(p['S'] for p in P).reshape(h, w); N = sum(p['N'] for p in P).reshape(h, w)
G['ma'] = np.where(N > 0, S / np.maximum(N, 1), np.nan).astype('f4')
print(len(parts), 'Ma parts', flush=True)

#find valid cells: those where all simulations and landuse/climate/terrain features have data
valid = np.ones((h, w), bool); summ = {'removed_by_layer': {}}
for k, a in [(k, G[v]) for k, v in ALL_MAPS.items()] + list(F.items()):
    before = int(valid.sum()); valid &= np.isfinite(a)
    summ['removed_by_layer'][k] = before - int(valid.sum())
summ['valid_cells'] = int(valid.sum())

#find which wells are on valid cells
inv = ~rasterio.Affine(*G['transform'])
tr = Transformer.from_crs('EPSG:4326', CRS.from_wkt(str(G['crs'])), always_xy=True)

def place(D):
    x, y = tr.transform(D.lon.values, D.lat.values)
    c, r = inv * (np.asarray(x), np.asarray(y))
    D = D.assign(ci=np.floor(r), cj=np.floor(c))
    D = D[np.isfinite(D.ci) & (D.ci >= 0) & (D.ci < h) & (D.cj >= 0) & (D.cj < w)].astype({'ci': 'i8', 'cj': 'i8'})
    D = D[valid[D.ci.values, D.cj.values]].copy()
    D['single'] = D.n_read == 1
    return D.reset_index(drop=True)

#get all wells plus wells since 1990 and since 2000 that are on valid cells
for tag in ('', '_since1990', '_since2000'):
    Dt = place(pd.read_pickle(WORK + f'obs_wells{tag}.pkl'))
    Dt.to_pickle(WORK + f'ltm_wells{tag}.pkl')
    summ['wells_in_valid' + tag] = len(Dt)
    if tag == '':
        D = Dt
Ds = D[~D.aqfr_type_cd.isin(CONFINED_CODES)] #Remove wells that are in confined aquifers
summ.update(nonconfined_wells=len(Ds), nonconfined_well_cells=int(len(np.unique(Ds.ci * w + Ds.cj))),
            single_reading_share=float(Ds.single.mean()),
            fewer_than_10_readings_share=float((Ds.n_read < 10).mean()))
print(json.dumps(summ, indent=1))
json.dump(summ, open(WORK + 'domain_summary.json', 'w'), indent=1)

#add the filtered well data and the valid mask to the grid file 
G.update(valid=valid, wi=Ds.ci.values, wj=Ds.cj.values, wdepth=Ds.well_depth_m.values.astype('f4'),
         aq=Ds.aqfr_type_cd.fillna('').values.astype('U1'))
np.savez_compressed(WORK + 'grid.npz', **G)
F['ok'] = valid
np.savez_compressed(WORK + 'feat.npz', **F)
for k, v in ALL_MAPS.items():
    a = G[v][valid]
    print(f'{k:16s} median {np.median(a):7.1f}  mean {a.mean():7.1f}  p90 {np.percentile(a, 90):7.1f}')
