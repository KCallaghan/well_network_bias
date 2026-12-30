"""
09_obs_wells.py — The observation wells: one row per well with its long-term median depth to
water. Used by the real-data checks and, as well locations, by the synthetic experiments.

Filters on individual readings (counts saved to obs_filters.json)
  1. static readings: qualifiers only from config.KEEP_QUALIFIERS (Static, Revised, GWSWAffected
     = affected by surface water; any order) or none; drops readings with any other flag, such as
     pumping, recently pumped, dry, flowing, obstructed or affected by tide
  2. depth to water >= 0 (readings above the land surface, e.g. flowing wells, are dropped)
  3. depth to water <= config.MAX_WTD (1,000 m)
  4. depth to water <= the well's depth, where the site record gives a depth > 0
  5. exact duplicates (same site, time and value) counted once
Per well: median of the remaining readings, number of readings, first and last year.
Wells without coordinates are dropped. Confined wells are kept here, with their aquifer
code; the analysis scripts drop config.CONFINED_CODES.

Inputs   config.MEASUREMENTS (01_get_measurements.py), config.SITES (00_get_sites.py)
Outputs  WORK/obs_wells.pkl, obs_wells_since1990.pkl, obs_wells_since2000.pkl (medians of the
         readings from all years, from 1990 on, from 2000 on), with columns
         site, wtd (m), n_read, first, last, lon, lat, aqfr_type_cd, well_depth_m
         WORK/obs_filters.json
Runtime about 5 minutes; memory ~6 GB (10 M readings).
"""
from config import WORK, MEASUREMENTS, SITES, MAX_WTD, KEEP_QUALIFIERS
import json
import numpy as np, pandas as pd

M = pd.read_csv(MEASUREMENTS, header=None, names=['site', 'value', 'time', 'qual', 'approval'],
                dtype=str, keep_default_na=False)
count = {'readings_raw': len(M)}
keep = {q: set(filter(None, q.split(';'))) <= KEEP_QUALIFIERS for q in M.qual.unique()}
M = M[M.qual.map(keep)]; count['after_static'] = len(M)
M['wtd'] = pd.to_numeric(M.value, errors='coerce') * 0.3048          # ft -> m
M = M[M.wtd.notna() & (M.wtd >= 0)]; count['after_nonnegative'] = len(M)
M = M[M.wtd <= MAX_WTD]; count['after_max_depth'] = len(M)

S = pd.read_csv(SITES, dtype={'site': str, 'aqfr_type_cd': str}, keep_default_na=False, na_values={'lon': [''], 'lat': [''], 'well_depth_ft': ['']})
S = S.drop_duplicates('site').set_index('site')
S['well_depth_m'] = S.well_depth_ft * 0.3048
S.loc[~(S.well_depth_m > 0), 'well_depth_m'] = np.nan                 # 0 or negative = not reported
S = S[['lon', 'lat', 'aqfr_type_cd', 'well_depth_m']]

wdm = S.well_depth_m.reindex(M.site).values
count['readings_with_well_depth'] = int(np.isfinite(wdm).sum())
M = M[~(np.isfinite(wdm) & (M.wtd.values > wdm))]; count['after_well_depth'] = len(M)
M = M.drop_duplicates(['site', 'time', 'value']); count['after_duplicates'] = len(M)
M['year'] = pd.to_numeric(M.time.str[:4], errors='coerce')
print(count, flush=True)


def per_well(X):
    g = X.groupby('site')
    D = pd.DataFrame({'wtd': g.wtd.median(), 'n_read': g.wtd.size(), 'first': g.year.min(), 'last': g.year.max()})
    D = D.join(S, how='left')
    has = D.lon.notna() & D.lat.notna()
    return D[has].reset_index(names='site'), int((~has).sum())


for tag, X in (('', M), ('_since1990', M[M.year >= 1990]), ('_since2000', M[M.year >= 2000])):
    D, nmiss = per_well(X)
    D.to_pickle(WORK + f'obs_wells{tag}.pkl')
    count['wells' + tag] = len(D); count['wells_without_coordinates' + tag] = nmiss
    print(tag or 'all years', 'wells', len(D), '| without coordinates', nmiss,
          '| single-reading share', round((D.n_read == 1).mean(), 3), flush=True)
json.dump(count, open(WORK + 'obs_filters.json', 'w'), indent=1)
