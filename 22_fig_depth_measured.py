"""
22_fig_depth_measured.py — share of cells by depth class in well observations,
simulations in well cells, and simulations across all land. Run after 10.

Share in each depth class (config.DEPTH_BINS) of
  Land, simulated    every land cell of the 5 km domain, depth from the map
  Wells, simulated   every well counts once, depth from the map in the well's 5 km cell
  Wells, measured    the same wells, each well's long-term median measured depth (09)
Land vs wells, both simulated: the effect of where the wells are. Simulated vs measured at the
same wells: map error, plus the difference between a point and a 5 km cell mean. Measured
depths of land without wells are unknown, so there is no "land, measured".

The wells are those of the synthetic test and of the main real-data check (non-confined, valid
cells). Readings above the land surface were dropped in 09, while the map keeps negative depths,
so "<2" is slightly underfilled for the measured depths.

Usage   python3 22_fig_depth_measured.py [map]      map from config.ALL_MAPS (default Zell2020)
Inputs  WORK/grid.npz, ltm_wells.pkl
Output  FIGS/fig_depth_measured_<map> (.png and .pdf), one column wide, no title
        WORK/depth_measured_<map>.json: the shares, also with every well cell counting once
"""
from config import WORK, ALL_MAPS, DEPTH_BINS, DEPTH_LABELS
from common import load_grid, load_obs_wells
from style import plt, save, COLUMN, LABEL
import json
import sys
import numpy as np

name = sys.argv[1] if len(sys.argv) > 1 else 'Zell2020'
if name not in ALL_MAPS:
    sys.exit(f'unknown map {name!r}; choose from {", ".join(ALL_MAPS)}')
G = load_grid(); valid = G['valid']; M = G[ALL_MAPS[name]]
D = load_obs_wells('', valid)
if len(D) != len(G['wi']):
    sys.exit(f"ltm_wells.pkl has {len(D):,} wells but grid.npz has {len(G['wi']):,}: rerun 10_domain.py")
C = D.groupby(['ci', 'cj']).wtd.median().reset_index()          # one median measured depth per cell

depths = {'land_simulated': M[valid], 'wells_simulated': M[D.ci, D.cj], 'wells_measured': D.wtd.values,
          'cells_simulated': M[C.ci, C.cj], 'cells_measured': C.wtd.values}
cls = {k: np.digitize(d, DEPTH_BINS) - 1 for k, d in depths.items()}
share = {k: np.bincount(c, minlength=len(DEPTH_LABELS)) / len(c) for k, c in cls.items()}

fig, a = plt.subplots(figsize=(COLUMN, 2.6)); i = np.arange(len(DEPTH_LABELS)); wd = 0.27
for k, (key, col, lab) in enumerate([('land_simulated', '#257de0', 'Land, simulated'),
                                     ('wells_simulated', '#f47230', 'Wells, simulated'),
                                     ('wells_measured', '#191919', 'Wells, measured')]):
    a.bar(i + (k - 1) * wd, share[key] * 100, wd * 0.93, color=col, label=lab)
a.set_xticks(i, DEPTH_LABELS); a.set_xlabel('Water-table depth (m)'); a.set_ylabel('Share (%)')
fig.legend(loc='upper center', ncol=3, columnspacing=1.0, handlelength=1.0, handletextpad=0.4, borderaxespad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, f'fig_depth_measured_{name}')

same = float((cls['wells_simulated'] == cls['wells_measured']).mean())
deeper = float((cls['wells_measured'] > cls['wells_simulated']).mean())
json.dump({'map': name, 'classes_m': DEPTH_LABELS, 'n': {k: len(d) for k, d in depths.items()},
           'share': {k: s.tolist() for k, s in share.items()},
           'median_m': {k: float(np.median(d)) for k, d in depths.items()},
           'wells_same_class': same, 'wells_measured_in_deeper_class': deeper},
          open(WORK + f'depth_measured_{name}.json', 'w'), indent=1)

print(f'saved fig_depth_measured_{name}; simulated = {LABEL[name]}; share of each group (%) by depth class (m)')
print(f'{"":17}' + ''.join(f'{b:>8}' for b in DEPTH_LABELS) + '  median (m)          n')
for k, s in share.items():
    print(f'{k:17}' + ''.join(f'{v * 100:8.1f}' for v in s) + f'{np.median(depths[k]):12.1f} {len(depths[k]):10,}')
print(f'same wells: measured and simulated in the same class {same:.0%}, measured in a deeper class {deeper:.0%}, '
      f'in a shallower class {1 - same - deeper:.0%}')
