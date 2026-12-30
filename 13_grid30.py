"""
13_grid30.py — The 30 arc-second (~1 km) lat/lon grid for the resolution check.

Run after 04_ma.py (all workers) and 10_domain.py.

Zell (250 m), Fan 2017 (30"), WTM (30"), Janssen V3 (15") and Ma (1") are fine enough for
30"; G³M and the Reinecke ensemble (5') are not and are left out. Every map loses its
open-water pixels at native resolution before it is put on the grid (average for finer
maps, nearest for the 30" maps), and a 30" pixel that is mostly open water is outside the
domain. valid = every one of the five maps has a value. The wells are the same
non-confined observation wells as at 5 km, placed in 30" pixels.

Grid    config.GRID30 (lon −125 to −66, lat 24 to 50, 1/120°). Pixels are not equal-area;
        14_synthetic30.py weights them by cos(latitude).
Output  WORK/grid30.npz: zell, fan, wtm, jan, ma, valid, wi, wj, y1, x0, d
Runtime about 10 minutes; peak memory ~8 GB.
"""
from config import WORK, GRID30, WATER_MAX
from common import load_obs_wells
from readers import read_zell, read_fan2017, read_wtm, read_janssen
from water import mask_water, water_fraction
import glob
import numpy as np
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin

# --- Grid definition ---
x0, x1, y0, y1, d = (GRID30[k] for k in ('x0', 'x1', 'y0', 'y1', 'd'))
W = int(round((x1 - x0) / d)); H = int(round((y1 - y0) / d)); T = from_origin(x0, y1, d, d)
box = (x0 - 0.1, y0 - 0.1, x1 + 0.1, y1 + 0.1)


def warp(a, st, scrs, rs=Resampling.average):
    """Reproject onto the 30" grid. Average for finer sources; nearest for sources already at 30"."""
    out = np.full((H, W), np.nan, 'f4')
    reproject(a.astype('f4'), out, src_transform=st, src_crs=scrs, dst_transform=T, dst_crs='EPSG:4326',
              resampling=rs, src_nodata=np.nan, dst_nodata=np.nan, num_threads=4)
    return out


# Every native map: remove open-water pixels at native resolution, then put on the 30" grid.
a, st, c = read_wtm(box); wtm = warp(mask_water(a, st, c), st, c, Resampling.nearest); del a       # native 30"
a, st, c = read_fan2017(box); fan = warp(mask_water(a, st, c), st, c, Resampling.nearest); del a   # native 30"
a, st, c = read_zell(); zell = warp(mask_water(a, st, c), st, c); del a                           # 250 m -> average
a, st, c = read_janssen(box); jan = warp(mask_water(a, st, c), st, c); del a                      # 15" -> average

# Ma: full-resolution sums and counts per 30" pixel from 04_ma.py (open water already removed).
parts = sorted(glob.glob(WORK + 'ma_part*.npz'))
S30 = sum(np.load(f)['S30'] for f in parts).reshape(H, W); N30 = sum(np.load(f)['N30'] for f in parts).reshape(H, W)
ma = np.where(N30 > 0, S30 / np.maximum(N30, 1), np.nan).astype('f4')

# A 30" pixel that is mostly open water is outside the domain for every map.
wf = water_fraction((H, W), T, 'EPSG:4326')
water30 = wf > WATER_MAX
valid = np.isfinite(zell) & np.isfinite(fan) & np.isfinite(wtm) & np.isfinite(jan) & np.isfinite(ma) & ~water30
print('valid cells', valid.sum(), '| mostly-water pixels excluded', int(water30.sum()))

# --- Wells: the non-confined observation wells in the 5 km domain (10_domain.py), in 30" pixels ---
D = load_obs_wells()
ci = np.floor((y1 - D.lat.values) / d); cj = np.floor((D.lon.values - x0) / d)
ok = np.isfinite(ci) & np.isfinite(cj) & (ci >= 0) & (ci < H) & (cj >= 0) & (cj < W)
ci = ci[ok].astype(int); cj = cj[ok].astype(int); k = valid[ci, cj]; ci, cj = ci[k], cj[k]
print('wells in domain', len(ci), 'unique px', len(np.unique(ci * W + cj)))

np.savez(WORK + 'grid30.npz', zell=zell, fan=fan, wtm=wtm, jan=jan, ma=ma, valid=valid,
         wi=ci, wj=cj, y1=y1, x0=x0, d=d)
for k, a in [('zell', zell), ('fan', fan), ('wtm', wtm), ('jan', jan), ('ma', ma)]:
    print(k, np.percentile(a[valid], [10, 50, 90]), 'wells median', np.median(a[ci, cj]))
