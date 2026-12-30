"""
00_get_sites.py — Download every USGS groundwater site with its location, aquifer type and
well depth (USGS Water Data OGC API, collection "monitoring-locations"; no key needed).

Note - this does not get the depth to water measurements! We're getting latitude and longitude,
and well depth which is used later for quality control.

Site types: GW (well) and its subtypes (collector, extensometer, hyporheic, interconnected
wells, multiple wells, test hole). Coordinates come from the API in WGS84.

Output  config.SITES (csv.gz): site, lon, lat, site_type, aqfr_type_cd, well_depth_ft
        (aqfr_type_cd: C/M confined single/multiple, U/N unconfined single/multiple, X mixed)
Skipped if the file exists (use --force to download again). Runtime about 5 minutes.
"""
from config import SITES
from common import ssl_context, get_json, next_link
import csv, gzip, os, sys

TYPES = ['GW', 'GW-CR', 'GW-EX', 'GW-HZ', 'GW-IW', 'GW-MW', 'GW-TH']
BASE = ('https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items?f=json&limit=50000'
        '&properties=id,site_type_code,aquifer_type_code,well_constructed_depth&site_type_code=')
if os.path.exists(SITES) and '--force' not in sys.argv:  #don't repeat the download if the data has already been downloaded
    print(f'{SITES} exists; nothing to do (run with --force to download again)')
    sys.exit(0)
os.makedirs(os.path.dirname(SITES), exist_ok=True)
ctx = ssl_context(); n = 0
tmp = SITES + '.part'
with gzip.open(tmp, 'wt', newline='') as f:
    wr = csv.writer(f); wr.writerow(['site', 'lon', 'lat', 'site_type', 'aqfr_type_cd', 'well_depth_ft'])
    for t in TYPES:
        url = BASE + t
        while url:
            d = get_json(url, ctx)
            for ft in d['features']:
                p = ft['properties']; g = ft.get('geometry') or {}
                lon, lat = (g.get('coordinates') or [None, None])[:2]
                wr.writerow([p['id'], lon, lat, p['site_type_code'], p['aquifer_type_code'] or '',
                             '' if p['well_constructed_depth'] is None else p['well_constructed_depth']])
            n += len(d['features']); url = next_link(d)
            print(t, n, flush=True)
os.replace(tmp, SITES)
print('done', n, 'sites ->', SITES)
