"""
water.py — Open-water mask from NLCD, so every WTD map is aggregated over land only.
Run as a script by 02_water_mask.py; imported by the gridding scripts.

Why
---
Wells measure groundwater under land. A 5 km (or 30") cell mean that includes lake or
river surface is pulled shallow (WTM, for example, represents lakes as water above the
surface: positive in its original file, negative here because we switch signs to be 
consistent across all simulations), so a map that represents lakes would be penalized 
at wells near lakes, and lake cells would add "error" to the domain-wide truth in the 
synthetic test. Instead of clipping depths at 0 (which would also hide genuine 
above-surface values on land), every map is masked with ONE common open-water mask 
before aggregation. Depths above the surface on land still count as error.
Because G³M and the Reinecke ensemble have coarser resolutions and are not aggregated,
the open-water mask is not applied to them.

What it does
------------
Running this file writes WORK/nlcd_water.tif on the NLCD grid: 1 = open water (NLCD class 11),
0 = any other classified land cover, 255 = no data (codes 0 and 250, and outside CONUS).

Other scripts import:
  water_fraction(shape, transform, crs)   share of open water in each pixel of any grid
                                          (GDAL "average" of the 0/1 raster; NaN with no NLCD)
  mask_water(a, transform, crs)           copy of `a` with pixels whose water share exceeds
                                          config.WATER_MAX (0.5) set to NaN
For coarse maps (G³M and the Reinecke ensemble, 5'), no mask is applied: their cells are
larger than 5 km, they represent no lakes, and they are interpolated (bilinear) anyway.

Input   config.NLCD     Output  WORK/nlcd_water.tif
"""
from config import WORK, NLCD, WATER_MAX
import os
import numpy as np, rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling

WATER_TIF = WORK + 'nlcd_water.tif'


def build():
    with rasterio.open(NLCD) as src: #you need to have the NLCD raster downloaded before you start; we just open it here
        prof = src.profile.copy()
        prof.update(driver='GTiff', dtype='uint8', nodata=255, count=1, compress='deflate',
                    tiled=True, blockxsize=512, blockysize=512, BIGTIFF='IF_SAFER')
        with rasterio.open(WATER_TIF, 'w', **prof) as dst:
            B = 4096
            for r0 in range(0, src.height, B):
                for c0 in range(0, src.width, B):
                    win = Window(c0, r0, min(B, src.width - c0), min(B, src.height - r0))
                    a = src.read(1, window=win)
                    #conversion to a binary mask: where a=11 (open water), output 1, otherwise 0.
                    out = np.where(a == 11, 1, 0).astype('uint8') 
                    #add a nodata class to the mask: if the NLCD data records nodata (usually 250, but 0 in older 
                    #releases, and 255 as a common nodata check). The final out file will have
                    #0 for 'not water', 1 for 'water', and 255 for 'nodata'.
                    out[(a == 0) | (a == 250) | (a == 255)] = 255
                    dst.write(out, 1, window=win)
                print('rows', min(r0 + B, src.height), '/', src.height, flush=True)
    print('wrote', WATER_TIF)

# Get the water fraction in cells of another grid, i.e., the 5 km common grid used for our analysis. 
# Uses average resampling to get the fraction of water cells within each coarser cell.
def water_fraction(shape, transform, crs):
    """Share of open water (0-1) in each pixel of the grid (shape, transform, crs); NaN where NLCD has no data."""
    if not os.path.exists(WATER_TIF):
        raise FileNotFoundError(f'{WATER_TIF} missing: run 02_water_mask.py first')
    out = np.full(shape, np.nan, 'f4')
    with rasterio.open(WATER_TIF) as src:
        reproject(rasterio.band(src, 1), out, src_nodata=255, dst_transform=transform, dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.average, num_threads=4)
    return out

# Removes pixels with more than WATER_MAX water in them (0.5 in the original runs)
def mask_water(a, transform, crs):
    """Return a float32 copy of `a` with open-water pixels (share > WATER_MAX) set to NaN."""
    f = water_fraction(a.shape, transform, crs)
    out = a.astype('f4', copy=True)
    out[f > WATER_MAX] = np.nan                    # NaN share (outside NLCD) compares False: kept
    print(f'  water mask: {np.nanmean(f > WATER_MAX):.4f} of pixels removed', flush=True)
    return out


if __name__ == '__main__':
    build()
