"""
26_fig_depth_cells.py — Depth classes of land cells vs well cells, for any simulation. Run after 10.

The second bars are the share of the 5 km cells that hold at least one well (each well cell once), 
not the share of wells. Both bars use the depth of the chosen simulation.

Usage   python3 26_fig_depth_cells.py [map | all]
        map from config.ALL_MAPS (default Zell2020); 'all' makes one figure per simulation
Input   WORK/grid.npz
Output  FIGS/fig_depth_strata_cells_<map> (.png and .pdf), one column wide, no title
Prints  the shares, and well cells / land cells per class: above 1 = over-sampled by wells
"""
from config import ALL_MAPS, DEPTH_BINS, DEPTH_LABELS
from common import load_grid
from style import plt, save, COLUMN
import sys
import numpy as np

arg = sys.argv[1] if len(sys.argv) > 1 else 'Zell2020'
if arg != 'all' and arg not in ALL_MAPS:
    sys.exit(f'unknown map {arg!r}; choose from all, {", ".join(ALL_MAPS)}')
names = list(ALL_MAPS) if arg == 'all' else [arg]

G = load_grid(); valid = G['valid']
has_well = np.zeros(valid.shape, bool); has_well[G['wi'], G['wj']] = True
has_well &= valid


def share(depth):
    """Fraction of the cells in each depth class."""
    return np.bincount(np.digitize(depth, DEPTH_BINS) - 1, minlength=len(DEPTH_LABELS)) / len(depth)


print(f'{valid.sum():,} land cells, {has_well.sum():,} well cells')
print(f'{"depth class (m)":28}' + ''.join(f'{b:>8}' for b in DEPTH_LABELS))
for name in names:
    M = G[ALL_MAPS[name]]
    land, cells = share(M[valid]), share(M[has_well])

    fig, a = plt.subplots(figsize=(COLUMN, 2.5)); i = np.arange(len(DEPTH_LABELS)); wd = 0.38
    a.bar(i - wd / 2 - 0.01, land * 100, wd, color='#257de0', label='Land cells')
    a.bar(i + wd / 2 + 0.01, cells * 100, wd, color='#f47230', label='Well cells')
    a.set_xticks(i, DEPTH_LABELS); a.set_xlabel('"True" water-table depth (m)'); a.set_ylabel('Share (%)')
    a.set_ylim(0, max(land.max(), cells.max()) * 125)      # room for the legend
    a.legend(loc='upper right', ncol=2)
    fig.tight_layout(); save(fig, f'fig_depth_strata_cells_{name}')

    ratio = np.divide(cells, land, out=np.full(len(land), np.nan), where=land > 0)
    print(f'{name:16}land cells %' + ''.join(f'{v * 100:8.1f}' for v in land))
    print(f'{"":16}well cells %' + ''.join(f'{v * 100:8.1f}' for v in cells))
    print(f'{"":16}well / land ' + ''.join(f'{v:8.2f}' for v in ratio))
