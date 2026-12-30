"""
07_landcover.py — Land-cover shares per 5 km cell from NLCD (30 m). Run after 03_maps_5km.py.

What it does
  Counts, for every 5 km cell, how many NLCD pixels fall in each class group and divides
  by the number of classified pixels in the cell. The result is the share of the cell
  covered by water, developed land, barren land, forest, shrub, grassland, pasture/hay,
  cultivated crops and wetland. These shares become covariates in the reweighting.

Class groups (NLCD legend codes)
  water 11 | developed 21-24 | barren 31 + 12 (perennial ice/snow, tiny in CONUS)
  forest 41-43 | shrub 51-52 | grass 71-74 | pasture 81 | crops 82 | wetland 90, 95
  Codes 0 and 250 (no data / unclassified) and anything else are ignored.
  The groups are listed in config.LC_GROUPS; the output arrays are named 'lc_<group>'.

Input   config.NLCD ($WB_NLCD): any single-band NLCD land-cover raster for CONUS, e.g.
        Annual NLCD (Annual_NLCD_LndCov_<year>_CU_C1V*.tif) or NLCD 2019/2021 (.img or .tif).
        The paper uses Annual NLCD 2025.
Output  WORK/landcover.npz: one float32 (H, W) array per group, plus 'lc_npix' (classified
        pixels counted per cell). Cells with fewer than half the expected pixels are NaN.

How pixels are assigned to cells
  The raster is read in windows of 4096 x 4096 pixels (~120 km). For each window the
  pixel-centre -> 5 km-cell mapping is an affine fit to 9 points transformed with pyproj
  from the NLCD CRS (usually EPSG:5070, NAD83 Albers) to our grid CRS (WGS84 Albers with
  the same parameters). Over 120 km the fit error is far below one 30 m pixel; the script
  checks this and stops if any window's error exceeds 15 m. Pixels are then counted with
  np.bincount, which is exact (no resampling of categories).
Runtime  roughly 10–30 min for CONUS on a laptop; memory ~1 GB.
"""
from config import WORK, NLCD, LC_GROUPS
from common import load_grid
import numpy as np, rasterio
from rasterio.windows import Window
from rasterio.crs import CRS
from pyproj import Transformer

CODES = {'water': [11], 'developed': [21, 22, 23, 24], 'barren': [31, 12],
         'forest': [41, 42, 43], 'shrub': [51, 52], 'grass': [71, 72, 73, 74],
         'pasture': [81], 'crops': [82], 'wetland': [90, 95]}
assert list(CODES) == LC_GROUPS, 'keep CODES and config.LC_GROUPS in the same order'
K = len(CODES)
lut = np.full(256, K, np.int64)                      # lut is a lookup table. K = "not counted"
for g, (name, codes) in enumerate(CODES.items()):
    lut[codes] = g

G = load_grid()
H, W = G['zell'].shape; gt = rasterio.Affine(*G['transform']); inv = ~gt
counts = np.zeros(H * W * (K + 1), np.int64)

with rasterio.open(NLCD) as src:
    print(NLCD, src.crs, src.res, src.width, 'x', src.height, flush=True)
    tr = Transformer.from_crs(src.crs, CRS.from_wkt(str(G['crs'])), always_xy=True)
    B = 4096
    for r0 in range(0, src.height, B):
        for c0 in range(0, src.width, B):
            win = Window(c0, r0, min(B, src.width - c0), min(B, src.height - r0))
            a = src.read(1, window=win)
            if not (lut[a] < K).any():
                continue                              # all no-data (ocean, outside CONUS)
            wt = src.window_transform(win)
            # Affine map (col, row) of a pixel centre -> fractional (col, row) on the 5 km grid,
            # fitted on a 3x3 set of points across the window.
            cc, rr = np.meshgrid(np.linspace(0, win.width, 3), np.linspace(0, win.height, 3))
            cc, rr = cc.ravel(), rr.ravel()
            xs, ys = wt * (cc, rr)
            X, Y = tr.transform(xs, ys)
            gc, gr = inv * (np.asarray(X), np.asarray(Y))
            A = np.c_[cc, rr, np.ones_like(cc)]
            pc, *_ = np.linalg.lstsq(A, gc, rcond=None); pr, *_ = np.linalg.lstsq(A, gr, rcond=None)
            err = max(np.abs(A @ pc - gc).max(), np.abs(A @ pr - gr).max()) * abs(gt.a)
            assert err < 15, f'affine fit error {err:.1f} m in window {r0},{c0}; reduce B'
            col = np.arange(win.width) + 0.5; row = np.arange(win.height) + 0.5
            gcol = np.floor(pc[0] * col[None, :] + pc[1] * row[:, None] + pc[2]).astype(np.int64)
            grow = np.floor(pr[0] * col[None, :] + pr[1] * row[:, None] + pr[2]).astype(np.int64)
            cls = lut[a]
            m = (cls < K) & (gcol >= 0) & (gcol < W) & (grow >= 0) & (grow < H)
            idx = (grow[m] * W + gcol[m]) * (K + 1) + cls[m]
            counts += np.bincount(idx, minlength=counts.size)
        print('rows done', min(r0 + B, src.height), '/', src.height, flush=True)
    px_area = abs(src.res[0] * src.res[1])

counts = counts.reshape(H, W, K + 1)[..., :K]
n = counts.sum(-1)
full = (abs(gt.a) * abs(gt.e)) / px_area             # pixels expected in a full 5 km cell (~27,800)
out = {'lc_npix': n.astype('f4')}
enough = n >= 0.5 * full
for g, name in enumerate(CODES):
    out['lc_' + name] = np.where(enough, counts[..., g] / np.maximum(n, 1), np.nan).astype('f4')
np.savez_compressed(WORK + 'landcover.npz', **out)

v = np.isfinite(G['zell'])
print('cells with land cover', int(enough.sum()), '| Zell land cells without:', int((v & ~enough).sum()))
for name in CODES:
    a = out['lc_' + name][v & enough]
    print(f'{name:10s} mean share {a.mean():.3f}  cells >50%: {(a > 0.5).mean():.3f}')
