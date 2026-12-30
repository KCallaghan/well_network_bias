"""
03_maps_5km.py — Build the 5 km grid and put six of the seven WTD maps on it
(Ma, which needs a long read of its own, is 04_ma.py).

The grid
  Zell & Sanford's 250 m Albers equal-area grid aggregated 20 x 20 (config.ZELL_BLOCK):
  5 km cells of equal area, upper-left corner shared with the Zell map.

Each map (depth positive below the land surface; negative = water above the land, kept)
  Zell 2020, 250 m     open water removed, block mean of the land pixels; a cell needs at
                       least half of its 400 pixels to be land with data
  Fan 2017, 30"        open water removed, area-weighted mean (GDAL 'average')
  WTM 2025, 30"        same
  Janssen V3, 15"      same
  Reinecke 2024, 5'    bilinear, no water mask (cells coarser than 5 km)
  G³M, 5'              bilinear, no water mask
Open water = native pixels with NLCD open-water share > config.WATER_MAX (02_water_mask.py).

Check the line that 03 prints for Fan 2017: the variable it used and whether it flipped
the sign (set WB_FAN2017_VAR if the wrong variable was picked).

Inputs  config.ZELL, FAN2017, WTM, JANSSEN, REINECKE, G3M; WORK/nlcd_water.tif
Output  WORK/grid.npz: zell, fan, wtm, jan, rein, g3m (float32, m), transform, crs (WKT)
Runtime about 10 minutes; peak memory ~4 GB (the Zell map).
"""
from config import WORK, ZELL_BLOCK
from readers import read_zell, read_fan2017, read_wtm, read_janssen, read_reinecke, read_g3m
from water import mask_water
import numpy as np
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin

# --- Zell: block mean of land pixels; defines the grid ---
B = ZELL_BLOCK
za, t, crs = read_zell()
za = mask_water(za, t, crs)
H, W = za.shape; h, w = H // B, W // B
za = za[:h * B, :w * B].reshape(h, B, w, B)
m = np.isfinite(za)
s = np.where(m, za, 0).sum((1, 3)); c = m.sum((1, 3)); del za, m
zell = np.where(c >= B * B / 2, s / np.maximum(c, 1), np.nan).astype('f4')
gt = from_origin(t.c, t.f, t.a * B, t.a * B)


def to_grid(a, st, scrs, resampling):
    out = np.full((h, w), np.nan, 'f4')
    reproject(a.astype('f4'), out, src_transform=st, src_crs=scrs, dst_transform=gt, dst_crs=crs,
              resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan, num_threads=4)
    return out


maps = {'zell': zell}
for name, reader in (('fan', read_fan2017), ('wtm', read_wtm), ('jan', read_janssen)):
    a, st, c_ = reader()
    maps[name] = to_grid(mask_water(a, st, c_), st, c_, Resampling.average); del a
for name, reader in (('rein', read_reinecke), ('g3m', read_g3m)):
    maps[name] = to_grid(*reader(), Resampling.bilinear)

#get valid cells and print 10th, 50th, and 90th percentiles of WTD values to confirm everything looks alright.
np.savez_compressed(WORK + 'grid.npz', **maps, transform=np.array(gt)[:6], crs=crs.to_wkt())
land = np.isfinite(zell)
for k, a in maps.items():
    print(f'{k:5s} cover of Zell land cells {np.isfinite(a[land]).mean():.4f}  '
          f'percentiles 10/50/90 {np.round(np.nanpercentile(a[land], [10, 50, 90]), 1)}')
