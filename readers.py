"""
readers.py — Read each native WTD map in one consistent form. Used by 03_maps_5km.py,
13_grid30.py and 16_native.py. File locations are in config.py.

Every reader returns (a, transform, crs):
  a          float32 depth to water table in m, positive below the land surface, negative
             above it (no clipping), NaN for no data. Not water-masked; callers apply
             water.mask_water where the map is finer than the target grid.
  transform  affine geotransform of `a` (north-up)
  crs        CRS of `a`
Lat/lon maps are cropped to BOX (CONUS plus a margin) to keep memory small.
"""
from config import ZELL, FAN2017, FAN2017_VAR, WTM, JANSSEN, REINECKE, G3M
import numpy as np, pandas as pd, rasterio, xarray as xr
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

BOX = (-126.0, 23.0, -65.0, 51.0)          # lon min, lat min, lon max, lat max


def read_zell():
    """Zell & Sanford 2020, 250 m Albers (full CONUS; ~0.9 GB as float32)."""
    with rasterio.open(ZELL) as r:
        a = r.read(1).astype('f4'); t, c = r.transform, r.crs
    a[(a <= -9999) | ~np.isfinite(a)] = np.nan     # -9999 = nodata; negative DTW (above land) kept
    return a, t, c


def read_fan2017(box=BOX):
    """Fan et al. 2017 (PNAS) North America WTD, annual mean of the hourly simulation, 30" lat/lon
    netCDF (config.FAN2017).
    The variable is config.FAN2017_VAR, or 'WTD' if present, or the first data variable with
    lat/lon dimensions. A time/band dimension, if any, is reduced to its first step. If the file
    stores depth below surface as negative numbers (median < 0), the sign is flipped. A 'mask'
    variable (0 = ocean), if present, is applied."""
    ds = xr.open_dataset(FAN2017)
    latn = next(n for n in ('lat', 'latitude', 'y') if n in ds.coords or n in ds.dims)
    lonn = next(n for n in ('lon', 'longitude', 'x') if n in ds.coords or n in ds.dims)
    var = FAN2017_VAR or ('WTD' if 'WTD' in ds else
                          next(v for v in ds.data_vars if {latn, lonn} <= set(ds[v].dims) and v != 'mask'))
    da = ds[var]
    for dname in da.dims:
        if dname not in (latn, lonn):
            da = da.isel({dname: 0})
    la = ds[latn].values
    sl = slice(box[3], box[1]) if la[0] > la[-1] else slice(box[1], box[3])
    da = da.sel({latn: sl, lonn: slice(box[0], box[2])})
    a = da.values.astype('f4'); a[~np.isfinite(a) | (np.abs(a) > 1e20)] = np.nan
    if 'mask' in ds and var != 'mask':
        m = ds['mask']
        for dname in m.dims:
            if dname not in (latn, lonn):
                m = m.isel({dname: 0})
        a[m.sel({latn: sl, lonn: slice(box[0], box[2])}).values == 0] = np.nan
    med = np.nanmedian(a[::5, ::5])
    if med < 0:
        a = -a                                     # file stores depth below surface as negative
    print(f'Fan 2017: variable {var!r}, median {abs(med):.1f} m, sign flipped: {med < 0}', flush=True)
    lat = da[latn].values.astype('f8'); lon = da[lonn].values.astype('f8')
    dl = (lat[-1] - lat[0]) / (len(lat) - 1); dn = (lon[-1] - lon[0]) / (len(lon) - 1)  # float64 spacing: float32 coordinates drift
    if dl > 0:                                     # make row 0 the northern edge
        a = a[::-1]
    return a, from_origin(lon[0] - dn / 2, lat.max() + abs(dl) / 2, dn, abs(dl)), 'EPSG:4326'


def read_wtm(box=BOX):
    """WTM present day (Callaghan et al. 2025), 30" lat/lon. File: negative = depth, positive = lake."""
    with rasterio.open(WTM) as r:
        win = from_bounds(*box, r.transform)
        a = r.read(1, window=win).astype('f4'); t = r.window_transform(win); c = r.crs
    a[~np.isfinite(a)] = np.nan
    return -a, t, c                                # depth positive; lakes negative


def read_janssen(box=BOX):
    """Janssen, Tootchi & Ameli V3, 15" lat/lon."""
    with rasterio.open(JANSSEN) as r:
        win = from_bounds(*box, r.transform)
        a = r.read(1, window=win).astype('f4'); t = r.window_transform(win); c = r.crs
    a[(a < -1e30) | ~np.isfinite(a)] = np.nan
    return a, t, c


def read_reinecke():
    """Reinecke et al. 2024 ensemble mean, 5' lat/lon (global)."""
    with rasterio.open(REINECKE) as r:
        a = r.read(1).astype('f4'); t, c = r.transform, r.crs
    a[(a < -1e30) | ~np.isfinite(a)] = np.nan
    return a, t, c


def read_g3m():
    """G³M 1.0: CSV of cell centres (X=lon, Y=lat, WTD(m)) on a 1/12° grid, put back into a raster."""
    g = pd.read_csv(G3M)
    g = g[(g.X > -130) & (g.X < -60) & (g.Y > 20) & (g.Y < 55)]
    d = 1 / 12; x0, y1 = -130, 55
    gi = np.round((y1 - g.Y) / d - 0.5).astype(int); gj = np.round((g.X - x0) / d - 0.5).astype(int)
    a = np.full((int(35 / d), int(70 / d)), np.nan, 'f4'); a[gi, gj] = g['WTD(m)']
    return a, from_origin(x0, y1, d, d), 'EPSG:4326'
