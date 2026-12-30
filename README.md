# Well network bias: code

Tests whether the USGS groundwater-well network samples the land of the contiguous US (CONUS) fairly
enough to validate simulated water-table-depth (WTD) maps. Seven WTD maps are compared with each other
(each in turn playing the "true" water table) and with observed long-term median depths, at 5 km, at 30″ and
at their native resolutions. The wells are then reweighted to represent the land.

Every script has a docstring with its purpose, method, inputs, outputs and runtime. The numbered
scripts run in order; `run_all.sh` runs them all.

Code was written using Claude.

## 1. Setup

**Python 3.10+** with numpy, pandas, scipy, xarray, netCDF4, rasterio, pyproj, scikit-learn
and matplotlib. For example:

```
conda create -n wellbias -c conda-forge python=3.11 numpy pandas scipy xarray netcdf4 rasterio pyproj scikit-learn matplotlib
```

**Machine.** 16 GB of RAM is enough. Plan for about 45 GB of free disk for the Ma file, plus space for the other inputs. Steps 00, 01 and 05 need internet access; no account or key is needed.

**Input data.** Download these before running, and unzip any archives. Steps 00, 01 and 05 fetch the USGS data and the Copernicus DEM themselves.

**Edit `config.py`.** It is the only file to edit. Each path can also be set with the environment
variable shown. Default locations are relative to `DATA`.

| Setting (env variable) | What | Default location | Source |
|---|---|---|---|
| `DATA` (`WB_DATA`) | folder for inputs and downloads | `../data`, next to the code | |
| `WORK` (`WB_WORK`) | intermediate grids and results | `../work` | |
| `FIGS` (`WB_FIGS`) | figures | `WORK/figs` | |
| `ZELL` (`WB_ZELL`) | Zell & Sanford 2020 depth to water, 250 m | `zell/Output_CONUS_trans_dtw/conus_MF6_SS_Unconfined_250_dtw.tif` | [ScienceBase](https://www.sciencebase.gov/catalog/item/631405c5d34e36012efa3190), `Output_CONUS_trans_dtw.zip` |
| `FAN2017` (`WB_FAN2017`) | Fan et al. 2017 North America annual-mean WTD, 30″. `WB_FAN2017_VAR` sets the variable name if auto-detection picks the wrong one | `fan2017/NAMERICA_WTD_annualmean.nc` | http://thredds-gfnl.usc.es/thredds/fileServer/GLOBALWTDFTP/annualmeans/NAMERICA_WTD_annualmean.nc (use http; https fails on that server) |
| `WTM` (`WB_WTM`) | WTM present-day WTD (Callaghan et al. 2025), 30″ | `wtm/NA_wtd_present.tif` | [HydroShare](https://www.hydroshare.org/resource/9eaa891ef9c44a19b3d40cdfcb1fe824/) |
| `JANSSEN` (`WB_JANSSEN`) | Janssen, Tootchi & Ameli ML map, V3, 15″ | `janssen/V3_140.tif` | [authors' Sync.com link](https://ln5.sync.com/dl/35b3ba230#qnug3ujb-ihwefgun-zvg225w6-9z8dccdm) |
| `MA` (`WB_MA`) | Ma et al. 2026 ML map, 1″ (36.6 GB) | `ma/wtd_mean_estimate_RF_additional_inputs_dummy_drop0LP_1s_CONUS2_m_v_20240813.tif` | [Zenodo 18504963](https://zenodo.org/records/18504963) |
| `REINECKE` (`WB_REINECKE`) | Reinecke et al. 2024 ensemble mean, 5′ | `reinecke/Reinecke_ensemble_MeanWaterTabelDepth_meter-from-land-surface.tif` | [Zenodo 7538161](https://zenodo.org/records/7538161), `MeanWaterTabelDepth_meter-from-land-surface.tif` (add `Reinecke_ensemble_` to its name, or set the path) |
| `G3M` (`WB_G3M`) | G³M 1.0 steady state (Reinecke et al. 2019), 5′ | `g3m/water_table_depth.csv` | [Zenodo 1315471](https://zenodo.org/records/1315471), inside `GMD-data.tar.gz` |
| `TERRACLIMATE` (`WB_TERRACLIMATE`) | folder of TerraClimate netCDFs for `ppt, pet, tmax, tmin, def, aet`: yearly files `TerraClimate_<var>_<year>.nc` for 1991–2020 | `terraclimate/` | [climatologylab.org](https://www.climatologylab.org/terraclimate.html) |
| `NLCD` (`WB_NLCD`) | Annual NLCD 2025 land cover, 30 m | `nlcd_2025/Annual_NLCD_LndCov_2025_CU_C1V2.tif` | [ScienceBase](https://www.sciencebase.gov/catalog/item/697b9279b66b0197c3043cc3), `Annual_NLCD_LndCov_2025_CU_C1V2.zip` |
| `SITES` (`WB_SITES`), `MEASUREMENTS` (`WB_MEASUREMENTS`) | USGS sites and depth-to-water readings, written by steps 00 and 01 | `usgs/gw_sites.csv.gz`, `usgs/fm72019.csv.gz` | [USGS Water Data API](https://api.waterdata.usgs.gov/) |
| `CA_BUNDLE` (`WB_CA_BUNDLE`) | custom HTTPS certificate bundle, only if your network needs one | none | |

Step 06 also accepts a 12-month normals file per variable, `TerraClimate19912020_<var>.nc`, and stops if the file does not hold 12 months (the server's normals files held only January when we checked in December 2026).

The analysis settings are also in `config.py`: map lists, covariate lists, sample sizes, number of draws, class breaks and reading filters.

## 2. Run

```
bash run_all.sh        # all steps; logs in logs/
bash run_all.sh 11     # from step 11 on (e.g. after changing an analysis setting)
NW_MA=6 NW_DEM=6 bash run_all.sh   # more parallel workers for steps 04 and 05 (default 4)
```

**Data preparation**

| Step | Script | Needs | Writes (in `WORK`) | Time |
|---|---|---|---|---|
| 00 | `00_get_sites.py` | internet | `SITES`: every USGS groundwater site, with location, aquifer type and well depth | 5 min |
| 01 | `01_get_measurements.py` | internet | `MEASUREMENTS`: every depth-to-water reading (parameter 72019, ~10 M); resumes if stopped | 15 min |
| 02 | `02_water_mask.py` | NLCD | `nlcd_water.tif` | few min |
| 03 | `03_maps_5km.py` | 02; Zell, Fan, WTM, Janssen, Reinecke, G³M | `grid.npz` (5 km grid and six maps) | 10 min |
| 04 | `04_ma.py k n` | 02, 03; Ma | `ma_part*.npz` (Ma at 5 km and 30″) | hours |
| 05 | `05_dem.py k n` | 03; internet (Copernicus DEM on AWS) | `dem_part*.npz` | 20 min |
| 06 | `06_climate.py` | 03; TerraClimate | `clim.npz` | few min |
| 07 | `07_landcover.py` | 03; NLCD | `landcover.npz` | 10–30 min |
| 08 | `08_features.py` | 05, 06, 07 | `feat.npz` (all covariates) | 1 min |
| 09 | `09_obs_wells.py` | 00, 01 | `obs_wells*.pkl`, `obs_filters.json` | 5 min |
| 10 | `10_domain.py` | 03, 04, 08, 09 | adds the Ma map, valid domain and wells to `grid.npz`; `ltm_wells*.pkl`, `domain_summary.json` | 1 min |

**Analysis**

| Step | Script | What | Needs | Writes (in `WORK`) | Time |
|---|---|---|---|---|---|
| 11 | `11_synthetic.py` | synthetic-truth test at 5 km | 10 | `results.json` | 5 min |
| 12 | `12_ml_aoa.py` | area of applicability; agreement between maps with and without wells | 10 | `ml_extra.json`, `DI.npy` | few min |
| 13 | `13_grid30.py` | 30″ grid of the five finer maps | 02, 04, 10 | `grid30.npz` | 10 min |
| 14 | `14_synthetic30.py` | synthetic-truth test at 30″ | 13 | `results30.json` | 10 min |
| 15 | `15_real.py` | maps against observed medians, unweighted and reweighted to the land | 10 | `real_results.json`, `weights_main.npz` | 3 min |
| 16 | `16_native.py` | the same at each map's native resolution | 02, 15; all map files | `native_results.json` | 10 min |
| 17 | `17_robust.py` | other covariates and weighting methods; block bootstrap | 10, 15 | `robust_results.json` | 5 min |
| 19 | `19_synthetic_reweight.py` | does reweighting recover the true error? | 10, 15 | `synthetic_reweight.json` | 5 min |

**Figures** (steps 23 and 24 also do analysis). Each is saved in `FIGS` as .png and .pdf; the numbers a caption
needs are printed to the log.

| Step | Script | Needs | Writes | Time |
|---|---|---|---|---|
| 18 | `18_figs_synthetic.py` | 11 | `fig_rmse_distributions`, `fig_error_and_wells_map` | 1 min |
| 20 | `20_fig_truth_ranking.py [truth] [null]` | 11 | `fig_ranking_<truth>[_null]` | 1 min |
| 21 | `21_fig_reported_vs_true.py [cells]` | 11, 14 | `fig_reported_vs_true[_cells]` | 1 min |
| 22 | `22_fig_depth_measured.py [map]` | 10 | `fig_depth_measured_<map>`; `depth_measured_<map>.json` | 1 min |
| 23 | `23_representation.py` | 12 | `fig_representation`; `representation.json`, `rel_density.npy` | 3 min |
| 24 | `24_spread_zones.py` | 12, 23 | `fig_spread_map_*`, `fig_spread_zones_*`; `spread_zones.csv`, `spread_zones.json`, `spread.npz` | 1 min |
| 25 | `25_fig_rank_ratio.py [wells]` | 17 | `fig_rank_ratio[_wells]` | 1 min |
| 26 | `26_fig_depth_cells.py [map \| all]` | 10 | `fig_depth_strata_cells_<map>` | 1 min |

`run_all.sh` makes the paper's versions: step 20 with `WTM2025`, step 21 with `cells`, the others with their defaults.
Run a script by itself for other versions, e.g. `python3 26_fig_depth_cells.py all`. Map names are the keys of
`ALL_MAPS` in `config.py`: `Zell2020`, `Fan2017`, `WTM2025`, `G3M`, `Reinecke2024ens`, `JanssenV3_ML`, `Ma2026_ML`.

Times are rough guides for a 4-core laptop.

**Steps 04 and 05** split their work among `n` parallel workers (`python3 04_ma.py k n`, for
`k = 0 … n−1`); `run_all.sh` does this for you. A stopped 04 worker resumes from its checkpoint if restarted with the same
`k n`. **Delete `WORK/ma_part*.npz` before rerunning 04** with a different number of workers, or after any change to
steps 02 or 03; otherwise it keeps the old results. Delete `WORK/dem_part*.npz` before rerunning 05 with fewer workers.

**Rerunning.** If you change an input, rerun everything downstream of the step that reads it. For example, a new NLCD file
means steps 02 on, and new TerraClimate files mean steps 06 on. Step 03 rewrites `grid.npz`, so step 10 must follow
it. Steps 00 and 01 skip downloads that are complete: use `00_get_sites.py --force`, or delete
`MEASUREMENTS` and its `.next` file, to download again. USGS adds and revises records, so a new download can change
well counts slightly.

## 3. Where the paper's figures and tables come from

| Paper | Step | File |
|---|---|---|
| Figure 1 | 18 | `fig_error_and_wells_map` |
| Figure 2 | 26 | `fig_depth_strata_cells_Zell2020` |
| Figure 3 | 21 | `fig_reported_vs_true_cells` |
| Figure 4 | 18 | `fig_rmse_distributions` |
| Figure 5 | 20 | `fig_ranking_WTM2025` |
| Figure 6 | 23 | `fig_representation` |
| Figure 7 | 25 | `fig_rank_ratio` |
| Table 2 | 16 | `native_results.json`, `declustered` |
| Table 3 | 15 | `real_results.json`, `ltm_all_notconfined` → `declustered` |
| Table 4 | 11 | `results.json`, the `WTM2025\|…` pairs |

## 4. Shared files

- `config.py`: paths and settings (the only file to edit)
- `common.py`: loading, metrics, reweighting and API helpers
- `readers.py`: reads each native WTD map in one convention
- `water.py`: the open-water mask
- `style.py`: figure style and map labels
- `run_all.sh`: runs every step in order

## 5. Conventions

- **Depth:** depth to water in metres, positive below the land surface and negative above it, with no clipping. Simulated values
  above the land surface count as error.
- **Log metrics:** `sign(d)·log10(|d|+1)`.
- **Bias:** candidate minus truth, or simulated minus observed. Negative means too shallow.
- **Open water:** removed from every map finer than the target grid before averaging. The 5′ maps (G³M and the Reinecke ensemble) are not masked.
- **Wells:** "non-confined" means the aquifer code is not C or M, so wells with no code are kept.
- **`wells_all` / `wellweighted`:** every well counts once. **`wells_declustered` / `declustered`:** every grid cell holding a well counts once.
- **Grids:** the 5 km grid is equal-area Albers. The 30″ grid is lat/lon, so its area averages are weighted by cos(latitude).
