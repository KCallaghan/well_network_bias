"""
06_climate.py — Climate covariates from TerraClimate 1991–2020 normals on the 5 km grid.

Download the TerraClimate data prior to running this script.

Per 5 km cell (bilinear from TerraClimate's 1/24° grid):
  P    mean annual precipitation (mm/yr)                  sum of monthly 'ppt'
  PET  reference ET, ASCE Penman–Monteith (mm/yr)         sum of monthly 'pet'
  AI   aridity index P / PET (computed after regridding)
  T    mean annual temperature (°C)                       mean of (tmax + tmin) / 2
  DEF  climatic water deficit (mm/yr), AET actual ET (mm/yr): saved for optional use
config.CLIMATE decides which of these are covariates.

Inputs (folder config.TERRACLIMATE). Per variable, either
  a) the normals file, 12 monthly steps:   TerraClimate19912020_<var>.nc (or TerraClimate_19912020_<var>.nc)
  b) 30 yearly files, 12 steps each:       TerraClimate_<var>_<year>.nc, 1991–2020
  <var> = ppt, pet, tmax, tmin, def, aet (global netCDF from climatologylab.org/terraclimate.html).
  The years are config.CLIM_YEARS. Only the CONUS box is read.
Output  WORK/clim.npz
Runtime a few minutes (longer from yearly files).
"""
from config import WORK, TERRACLIMATE, CLIM_YEARS
from common import load_grid
import os
import numpy as np, xarray as xr, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.crs import CRS

LAT = (20.0, 55.0); LON = (-130.0, -60.0)          # CONUS box, generous
y0, y1 = CLIM_YEARS


def _subset(da):
    """Cut the CONUS box out of a global field, whatever the latitude order."""
    la = da['lat'].values
    da = da.sel(lat=slice(LAT[1], LAT[0]) if la[0] > la[-1] else slice(*LAT))
    return da.sel(lon=slice(*LON))


def monthly_climatology(var):
    """(12, lat, lon) monthly means for var over the normals period, plus lat and lon."""
    norm = os.path.join(TERRACLIMATE, f'TerraClimate{y0}{y1}_{var}.nc')
    alt = os.path.join(TERRACLIMATE, f'TerraClimate_{y0}{y1}_{var}.nc')   # name used by some downloads
    if not os.path.exists(norm) and os.path.exists(alt):
        norm = alt
    if os.path.exists(norm):
        with xr.open_dataset(norm) as ds:
            da = _subset(ds[var]).load()
        assert da.sizes['time'] == 12, f'{norm}: expected 12 monthly steps'
        print(var, 'from normals file', os.path.basename(norm), flush=True)
        return da.values.astype('f8'), da['lat'].values, da['lon'].values
    files = [os.path.join(TERRACLIMATE, f'TerraClimate_{var}_{yr}.nc') for yr in range(y0, y1 + 1)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f'{var}: no {os.path.basename(norm)} and {len(missing)} yearly files '
                                f'missing, e.g. {missing[0]}')
    acc = None
    for f in files:                                  # running sum, one year at a time (memory)
        with xr.open_dataset(f) as ds:
            da = _subset(ds[var]).load()
        acc = da.values.astype('f8') if acc is None else acc + da.values
    print(var, f'from {len(files)} yearly files', flush=True)
    return acc / len(files), da['lat'].values, da['lon'].values


# --- Annual values from the monthly climatologies ---
ppt, lat, lon = monthly_climatology('ppt')
pet, _, _ = monthly_climatology('pet')
tmax, _, _ = monthly_climatology('tmax')
tmin, _, _ = monthly_climatology('tmin')
dfc, _, _ = monthly_climatology('def')
aet, _, _ = monthly_climatology('aet')

fields = dict(P=ppt.sum(0),                         # mm/yr (monthly totals summed)
              PET=pet.sum(0),
              T=((tmax + tmin) / 2).mean(0),        # °C
              DEF=dfc.sum(0),
              AET=aet.sum(0))
fields['PET'][fields['PET'] <= 0] = np.nan          # avoid AI = inf where PET is 0

# --- Regrid the 1/24° fields to the 5 km Albers grid (bilinear) ---
G = load_grid()
h, w = G['zell'].shape; gt = rasterio.Affine(*G['transform'])
# Spacing from the end points in float64 (coordinates may be stored as float32).
lat = lat.astype('f8'); lon = lon.astype('f8')
dlat = (lat[-1] - lat[0]) / (len(lat) - 1); dlon = (lon[-1] - lon[0]) / (len(lon) - 1)
flip = dlat > 0                                     # make north-up if latitude runs south->north


def warp(a):
    """Flip to north-up if needed, build the lat/lon geotransform, reproject to 5 km."""
    a = a[::-1] if flip else a
    st = from_origin(lon[0] - dlon / 2, lat.max() + abs(dlat) / 2, dlon, abs(dlat))
    out = np.full((h, w), np.nan, 'f4')
    reproject(a.astype('f4'), out, src_transform=st, src_crs='EPSG:4326',
              dst_transform=gt, dst_crs=CRS.from_wkt(str(G['crs'])),
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return out


out = {k: warp(a) for k, a in fields.items()}
out['AI'] = out['P'] / out['PET']                   # computed after regridding
np.savez_compressed(WORK + 'clim.npz', **out)

# 5th/50th/95th percentile and missing fraction over the Zell land cells
v = np.isfinite(G['zell'])
for k, a in out.items():
    print(k, np.nanpercentile(a[v], [5, 50, 95]), np.isnan(a[v]).mean())
