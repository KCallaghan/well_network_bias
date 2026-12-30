"""
04_ma.py — Average the full Ma et al. (2026) ML WTD map (1 arc-second, ~30 m) to the 5 km
grid and to the 30" grid.

Run after 03_maps_5km.py. The file is 36.6 GB, so the work is split among workers that can
run in parallel; each takes every nw-th block:
    for k in 0 1 2 3; do python3 04_ma.py $k 4 > ma_log$k.txt & done; wait
With no arguments it runs as a single worker. A worker that stops can be restarted with the
same arguments and resumes from its checkpoint. Use the same number of workers throughout.

How
  The file is read in 4096 x 4096-pixel blocks. In each block: no-data -> NaN, open-water
  pixels (NLCD share > config.WATER_MAX) -> NaN; every pixel centre is assigned to a 5 km cell
  and a 30" cell (exact pyproj transform on a control grid every 64 pixels, linear in
  between; error far below one pixel); sums and counts per cell are accumulated. A cell's
  value is the mean of its land pixels (10_domain.py and 13_grid30.py combine the parts).

Note: the file name says "mean_estimate"; the paper describes its map as the median of the
300 trees, so this may be the tree-mean map.

Inputs  config.MA, WORK/grid.npz, WORK/nlcd_water.tif
Output  WORK/ma_part{k}.npz: S, N (5 km) and S30, N30 (30"), flat arrays, and 'done'
Runtime up to several hours for the whole file with 4 workers (disk speed matters most).
"""
from config import WORK, MA, GRID30, WATER_MAX
from water import water_fraction
import os, sys
import numpy as np, rasterio
from rasterio.windows import Window
from rasterio.crs import CRS
from pyproj import Transformer

wid, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)

G = np.load(WORK + 'grid.npz', allow_pickle=True)
g5 = rasterio.Affine(*G['transform']); h, w = G['zell'].shape; crs5 = CRS.from_wkt(str(G['crs']))
x0, x1, y0, y1, d = (GRID30[k] for k in ('x0', 'x1', 'y0', 'y1', 'd'))
W30 = int(round((x1 - x0) / d)); H30 = int(round((y1 - y0) / d))
g30 = rasterio.Affine(d, 0, x0, 0, -d, y1)

part = f'{WORK}ma_part{wid}.npz'
if os.path.exists(part):
    P = np.load(part); S, N, S30, N30, done = P['S'], P['N'], P['S30'], P['N30'], int(P['done'])
else:
    S = np.zeros(h * w); N = np.zeros(h * w); S30 = np.zeros(H30 * W30); N30 = np.zeros(H30 * W30); done = 0

B = 4096; C = 64            # read block size; spacing of exact coordinate transforms (pixels)


def cell_index(bt, bh, bw, src_crs, dst_crs, dst_t, dh, dw):
    """Flat index of the destination cell holding each pixel centre of a bh x bw block
    (transform bt), or -1 outside the destination grid."""
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    cr = np.arange(0, bh + C, C).clip(max=bh) ; cc = np.arange(0, bw + C, C).clip(max=bw)
    cr = np.unique(cr); cc = np.unique(cc)
    CC, RR = np.meshgrid(cc, cr)
    xs, ys = bt * (CC + 0.5, RR + 0.5)            # pixel-centre coordinates at the control points
    X, Y = tr.transform(xs, ys)
    fc, fr = ~dst_t * (np.asarray(X), np.asarray(Y))   # fractional destination column/row
    # interpolate the control grid to every pixel (linear); control points are at cr, cc
    full_c = np.empty((bh, bw)); full_r = np.empty((bh, bw))
    rows = np.arange(bh); cols = np.arange(bw)
    for src_arr, out in ((fc, full_c), (fr, full_r)):
        tmp = np.array([np.interp(cols, cc, src_arr[i]) for i in range(len(cr))])   # along columns
        out[:] = np.array([np.interp(rows, cr, tmp[:, j]) for j in range(bw)]).T     # along rows
    ic = np.floor(full_c).astype(np.int64); ir = np.floor(full_r).astype(np.int64)
    inside = (ic >= 0) & (ic < dw) & (ir >= 0) & (ir < dh)
    return np.where(inside, ir * dw + ic, -1)


with rasterio.open(MA) as r:
    nod = r.nodata
    blocks = [(r0, c0) for r0 in range(0, r.height, B) for c0 in range(0, r.width, B)]
    mine = blocks[wid::nw]
    print(f'worker {wid}: {len(mine)} of {len(blocks)} blocks, resuming at {done}', flush=True)
    for k in range(done, len(mine)):
        r0, c0 = mine[k]
        win = Window(c0, r0, min(B, r.width - c0), min(B, r.height - r0))
        a = r.read(1, window=win).astype('f8')
        bad = ~np.isfinite(a) | (np.abs(a) > 1e30)
        if nod is not None:
            bad |= a == nod
        if not bad.all():
            bt = r.window_transform(win)
            a[water_fraction(a.shape, bt, r.crs) > WATER_MAX] = np.nan
            m = ~bad & np.isfinite(a)
            for idx_args, (Sx, Nx) in (((crs5, g5, h, w), (S, N)), (('EPSG:4326', g30, H30, W30), (S30, N30))):
                idx = cell_index(bt, a.shape[0], a.shape[1], r.crs, *idx_args)
                mm = m & (idx >= 0)
                if mm.any():                      # bincount over the block's index range only
                    ii = idx[mm]; lo = ii.min(); n_ = ii.max() - lo + 1
                    Sx[lo:lo + n_] += np.bincount(ii - lo, weights=a[mm], minlength=n_)
                    Nx[lo:lo + n_] += np.bincount(ii - lo, minlength=n_)
        if k % 20 == 0 or k == len(mine) - 1:
            print(wid, k + 1, '/', len(mine), flush=True)
            np.savez(part, S=S, N=N, S30=S30, N30=N30, done=k + 1)

np.savez(part, S=S, N=N, S30=S30, N30=N30, done=len(mine))
print('done', wid)
