"""
01_get_measurements.py — Download every discrete depth-to-water (WTD) measurement (parameter 72019,
feet below land surface) from the USGS Water Data OGC API, collection "field-measurements".

Pages of 50,000 records follow the API's "next" cursor and are appended to a gzipped CSV.
The cursor and the file size are saved after every page. Rerunning first cuts the file back to that
size, which removes a page left incomplete by an interruption, and resumes from there. Delete
config.MEASUREMENTS and its .next file to start over.

Output  config.MEASUREMENTS (csv.gz, no header): site, value_ft, time, qualifiers (';'-joined),
        approval status
Runtime about 15 minutes (~10 M records).
"""
from config import MEASUREMENTS
from common import ssl_context, get_json, next_link
import csv, gzip, os, sys

os.makedirs(os.path.dirname(MEASUREMENTS), exist_ok=True)
CURSOR = MEASUREMENTS + '.next'
START = ('https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items?f=json&limit=50000'
         '&parameter_code=72019&skipGeometry=true'
         '&properties=monitoring_location_id,value,time,qualifier,approval_status')
if os.path.exists(CURSOR):
    url, _, size = open(CURSOR).read().partition('\n'); url = url.strip()     # size is '' in files from older versions
    if not url:
        print(f'{MEASUREMENTS} is complete; nothing to do (delete it and {CURSOR} to download again)')
        sys.exit(0)
    if size:
        if os.path.getsize(MEASUREMENTS) < int(size):
            raise SystemExit(f'{MEASUREMENTS} is shorter than {CURSOR} says; delete both to download again')
        os.truncate(MEASUREMENTS, int(size))         # drop anything written after the last complete page

else:
    if os.path.exists(MEASUREMENTS):
        raise SystemExit(f'{MEASUREMENTS} exists without a cursor file; delete it to download again')
    url = START
    open(MEASUREMENTS, 'wb').close()


def save_cursor(url):
    """Next page and current file size, written in one step."""
    with open(CURSOR + '.part', 'w') as f:
        f.write(f"{url or ''}\n{os.path.getsize(MEASUREMENTS)}")
    os.replace(CURSOR + '.part', CURSOR)


if not os.path.exists(CURSOR):
    save_cursor(url)
ctx = ssl_context(); page = n = 0
while url:
    d = get_json(url, ctx)
    with gzip.open(MEASUREMENTS, 'at', newline='') as f:
        wr = csv.writer(f)
        for ft in d['features']:
            p = ft['properties']; q = p['qualifier']
            wr.writerow([p['monitoring_location_id'], p['value'], p['time'],
                         ';'.join(q) if isinstance(q, list) else (q or ''), p['approval_status']])
    n += len(d['features']); page += 1; url = next_link(d)
    save_cursor(url)
    if page % 10 == 0:
        print(page, 'pages', n, 'records', flush=True)
print('done', n, 'records this run ->', MEASUREMENTS)
