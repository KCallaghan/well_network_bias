"""
05_dem.py — Terrain sums per 5 km cell from the Copernicus GLO-90 DEM, read remotely from
the public AWS bucket (no download, no account).

Run after 03_maps_5km.py. Workers can run in parallel, like 04_ma.py:
    for k in 0 1 2 3; do python3 05_dem.py $k 4 > dem_log$k.txt & done; wait
With no arguments it runs as a single worker.

For every 1° x 1° tile over CONUS it reads overview level 1 (300 x 300 pixels per tile,
12", about 370 m), computes each pixel's slope, and accumulates per 5 km cell: the sum of
elevation (S), of elevation squared (S2), of slope (SL, m/m) and the pixel count (N).
08_features.py turns these into mean elevation, relief (SD of elevation) and mean slope.
Missing tiles (ocean) are skipped.

Input   Copernicus DEM COGs, https://copernicus-dem-90m.s3.amazonaws.com
Output  WORK/dem_part{k}.npz
Runtime about 20 minutes with 4 workers (network bound).
"""
from config import WORK, CA_BUNDLE
from common import load_grid, ssl_context
import sys, urllib.request
import numpy as np, rasterio
from rasterio.crs import CRS
from pyproj import Transformer

wid, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
env = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='5')
if CA_BUNDLE:
    env['CURL_CA_BUNDLE'] = CA_BUNDLE

G = load_grid(); h, w = G['zell'].shape; inv = ~rasterio.Affine(*G['transform'])
tr = Transformer.from_crs('EPSG:4326', CRS.from_wkt(str(G['crs'])), always_xy=True)
S = np.zeros((h, w)); S2 = np.zeros((h, w)); N = np.zeros((h, w)); SL = np.zeros((h, w))
tiles = [(la, lo) for la in range(24, 50) for lo in range(-125, -66)][wid::nw]

URL = 'https://copernicus-dem-90m.s3.amazonaws.com/'
have = set(urllib.request.urlopen(URL + 'tileList.txt', context=ssl_context(), timeout=60).read().decode().split())

with rasterio.Env(**env):
    for k, (la, lo) in enumerate(tiles):
        name = f'Copernicus_DSM_COG_30_N{la:02d}_00_W{-lo:03d}_00_DEM'
        if name not in have:
            continue                                   # no such tile (ocean)
        with rasterio.open(f'/vsicurl/{URL}{name}/{name}.tif', overview_level=1) as r:
            a = r.read(1).astype('f8'); T = r.transform
        ny, nx = a.shape
        LO, LA = np.meshgrid(T.c + (np.arange(nx) + 0.5) * T.a, T.f + (np.arange(ny) + 0.5) * T.e)
        dy = abs(T.e) * 111320; dx = T.a * 111320 * np.cos(np.radians(LA))   # pixel size (m)
        gy, gx = np.gradient(a)
        slope = np.hypot(gy / dy, gx / dx)
        X, Y = tr.transform(LO.ravel(), LA.ravel())
        cc, rr = inv * (np.asarray(X), np.asarray(Y))
        ci = np.floor(rr).astype(int); cj = np.floor(cc).astype(int)
        m = (ci >= 0) & (ci < h) & (cj >= 0) & (cj < w) & (a.ravel() > -1000)
        i, j, v = ci[m], cj[m], a.ravel()[m]
        np.add.at(S, (i, j), v); np.add.at(S2, (i, j), v * v)
        np.add.at(N, (i, j), 1); np.add.at(SL, (i, j), slope.ravel()[m])
        if k % 40 == 0:
            print(wid, k, '/', len(tiles), flush=True)

np.savez(f'{WORK}dem_part{wid}.npz', S=S, S2=S2, N=N, SL=SL)
print('done', wid, flush=True)
