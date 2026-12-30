"""
config.py — The one file to edit before running: folders, input files, and settings.

Every path can also be set with the environment variable named next to it, which
overrides the value here.
"""
import os

def _p(var, default):
    return os.path.expanduser(os.environ.get(var, default))

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = _p('WB_DATA', os.path.join(BASE, '..', 'data')).rstrip('/') + '/'    # downloaded inputs
WORK = _p('WB_WORK', os.path.join(BASE, '..', 'work')).rstrip('/') + '/'    # intermediate grids, results (JSON)
FIGS = _p('WB_FIGS', WORK + 'figs').rstrip('/') + '/'                       # figures (PNG and PDF)

# ---------------------------------------------------------------------------
# Input files (see README.md for sources)
# ---------------------------------------------------------------------------
ZELL = _p('WB_ZELL', DATA + 'zell/Output_CONUS_trans_dtw/conus_MF6_SS_Unconfined_250_dtw.tif')   # as unzipped
FAN2017 = _p('WB_FAN2017', DATA + 'fan2017/NAMERICA_WTD_annualmean.nc')
FAN2017_VAR = os.environ.get('WB_FAN2017_VAR', '')        # netCDF variable; '' = auto-detect (readers.py)
WTM = _p('WB_WTM', DATA + 'wtm/NA_wtd_present.tif')
JANSSEN = _p('WB_JANSSEN', DATA + 'janssen/V3_140.tif')
MA = _p('WB_MA', DATA + 'ma/wtd_mean_estimate_RF_additional_inputs_dummy_drop0LP_1s_CONUS2_m_v_20240813.tif')
REINECKE = _p('WB_REINECKE', DATA + 'reinecke/Reinecke_ensemble_MeanWaterTabelDepth_meter-from-land-surface.tif')
G3M = _p('WB_G3M', DATA + 'g3m/water_table_depth.csv')
TERRACLIMATE = _p('WB_TERRACLIMATE', DATA + 'terraclimate').rstrip('/') + '/'
NLCD = _p('WB_NLCD', DATA + 'nlcd_2025/Annual_NLCD_LndCov_2025_CU_C1V2.tif')
SITES = _p('WB_SITES', DATA + 'usgs/gw_sites.csv.gz')               # groundwater sites (00_get_sites.py)
MEASUREMENTS = _p('WB_MEASUREMENTS', DATA + 'usgs/fm72019.csv.gz')   # all 72019 readings (01_get_measurements.py)

for _d in (DATA, WORK, FIGS):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------
# The 5 km grid is Zell & Sanford's 250 m Albers grid aggregated 20 x 20 (03_maps_5km.py).
ZELL_BLOCK = 20
# 30 arc-second lat/lon grid for the resolution check.
GRID30 = dict(x0=-125.0, x1=-66.0, y0=24.0, y1=50.0, d=1 / 120)
# Open water: a native pixel whose NLCD open-water share exceeds this is treated as missing.
WATER_MAX = 0.5

# ---------------------------------------------------------------------------
# WTD maps: result name -> array name in grid.npz
# ---------------------------------------------------------------------------
PHYSICAL_MAPS = {'Zell2020': 'zell', 'Fan2017': 'fan', 'WTM2025': 'wtm', 'G3M': 'g3m', 'Reinecke2024ens': 'rein'}
ML_MAPS = {'JanssenV3_ML': 'jan', 'Ma2026_ML': 'ma'}
ALL_MAPS = {**PHYSICAL_MAPS, **ML_MAPS}
# Maps fitted or calibrated to NWIS water levels. Pairs of these may agree at wells partly
# because they were fitted to the same wells; results flag such pairs ('both_fit_to_nwis').
FIT_TO_NWIS = {'Zell2020', 'JanssenV3_ML', 'Ma2026_ML'}
NULL_DEPTH = 10.0            # the 'Null_10m' candidate: constant depth everywhere (m)

# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
KEEP_QUALIFIERS = {'Static', 'Revised', 'GWSWAffected'}   # field-measurement qualifiers kept
MAX_WTD = 1000.0              # m; deeper readings dropped
CONFINED_CODES = ['C', 'M']   # NWIS aquifer type: confined single / multiple (dropped)
UNCONFINED_CODES = ['U', 'N'] # unconfined single / multiple

# ---------------------------------------------------------------------------
# Covariates (arrays in feat.npz)
# ---------------------------------------------------------------------------
CLIM_YEARS = (1991, 2020)
TERRAIN = ['elev', 'relief', 'slope', 'elev_above_min55km']
CLIMATE = ['P', 'PET', 'AI', 'T']
LC_GROUPS = ['water', 'developed', 'barren', 'forest', 'shrub', 'grass', 'pasture', 'crops', 'wetland']
LANDCOVER = ['lc_' + g for g in LC_GROUPS]
REWEIGHT_COVS = TERRAIN + CLIMATE + LANDCOVER          # describe where wells sit (reweighting)
AOA_PREDICTORS = TERRAIN + CLIMATE + LANDCOVER         # area of applicability
AI_BREAKS = [0.5, 0.75, 1.0, 1.5]                      # aridity classes for the strata
RELIEF_BREAKS = [10, 30, 100]                          # relief classes (m, SD of elevation in a cell)
DEPTH_BINS = [-1e9, 2, 5, 10, 20, 50, 100, 1e9]        # WTD bins (m) for depth strata; first bin includes water above land
DEPTH_LABELS = ['<2', '2–5', '5–10', '10–20', '20–50', '50–100', '>100']

# ---------------------------------------------------------------------------
# Synthetic experiments
# ---------------------------------------------------------------------------
SAMPLE_SIZES = [100, 1000, 10000]   # n for wells / random / grid samples at 5 km
R = 500                             # draws per sample size
R_MATCH = 100                       # draws at the matched size (= number of well cells)
N30, R30 = 1000, 300                # sample size and draws at 30"
N_BOOT = 500                        # spatial block-bootstrap replicates (17_robust.py)
BLOCK_CELLS = 40                    # bootstrap block: 40 cells = 200 km

# ---------------------------------------------------------------------------
# HTTPS: a custom CA bundle, if your network needs one (leave None otherwise)
# ---------------------------------------------------------------------------
CA_BUNDLE = os.environ.get('WB_CA_BUNDLE') or None
