"""
02_water_mask.py — Open-water mask from NLCD (class 11) on the NLCD grid.

Every WTD map finer than the target grid (Zell, Fan 2017, WTM, Janssen, Ma) loses its
open-water pixels (share > config.WATER_MAX) before it is averaged to 5 km or 30",
so every map describes the water table under land, as wells do. See water.py.

Input   config.NLCD          Output  WORK/nlcd_water.tif (1 water, 0 land, 255 no data)
Runtime a few minutes.
"""
from water import build

build()
