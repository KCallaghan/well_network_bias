"""
20_fig_truth_ranking.py — Ranking of the maps when one map plays the truth. Run after 11.

Three columns, best map (lowest RMSE against the truth map) at the top:
  True ranking   every land cell of the 5 km domain            ('true')
  All wells      every well counts once                        ('wells_all')
  Well cells     every 5 km cell that holds a well counts once ('wells_declustered')
The number at each point is the RMSE (m). A line is orange where a map changes rank.

Usage   python3 20_fig_truth_ranking.py [truth] [null]
          truth  a map name from config.ALL_MAPS (default Fan2017)
          null   also rank the 10 m null model (off by default)
Output  FIGS/fig_ranking_<truth>[_null] (.png and .pdf). No title in the figure; the ranks are printed.
"""
from config import WORK, ALL_MAPS
from style import plt, save, SMALL, LABEL
import json
import sys

args = sys.argv[1:]
with_null = 'null' in args
truth = next((a for a in args if a != 'null'), 'Fan2017')
if truth not in ALL_MAPS:
    sys.exit(f'unknown truth {truth!r}; choose from {", ".join(ALL_MAPS)}')
COLS = [('true', 'True ranking\n(all land)'), ('wells_all', 'Ranking at\nall wells'),
        ('wells_declustered', 'Ranking at\nwell cells')]
MOVED, SAME = '#f47230', '#9a9a9a'

r = json.load(open(WORK + 'results.json'))
cands = [m for m in ALL_MAPS if m != truth] + (['Null_10m'] if with_null else [])
rmse = {key: {m: r[f'{truth}|{m}'][key]['rmse'] for m in cands} for key, _ in COLS}
order = {key: sorted(cands, key=rmse[key].get) for key, _ in COLS}
rank = {key: {m: i + 1 for i, m in enumerate(order[key])} for key, _ in COLS}

n = len(cands)
fig = plt.figure(figsize=(5.2, 0.9 + 0.33 * n))
H = fig.get_figheight()
ax = fig.add_axes([0.31, 0.22 / H, 0.38, 1 - 0.72 / H])
for m in cands:
    y = [rank[key][m] for key, _ in COLS]
    for i in range(len(COLS) - 1):
        moved = y[i] != y[i + 1]
        ax.plot([i, i + 1], y[i:i + 2], color=MOVED if moved else SAME, lw=1.8 if moved else 1.0,
                zorder=2 if moved else 1, clip_on=False)
    for i, (key, _) in enumerate(COLS):
        ax.text(i, y[i], f'{rmse[key][m]:.1f}', ha='center', va='center', fontsize=SMALL, color='#222', zorder=3,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#888', lw=0.6))
    ax.text(-0.27, y[0], f'{y[0]}  {LABEL[m]}', ha='right', va='center', color='#222')
    ax.text(2.27, y[-1], f'{y[-1]}  {LABEL[m]}', ha='left', va='center', color='#222')
ax.set_xlim(0, len(COLS) - 1); ax.set_ylim(n + 0.5, 0.5)
ax.set_xticks(range(len(COLS)), [lab for _, lab in COLS]); ax.xaxis.tick_top()
ax.tick_params(axis='x', length=0, labelsize=8, labelcolor='#222'); ax.set_yticks([])
ax.spines[:].set_visible(False)
#fig.text(0.5, 0.08 / H, f'Boxes: RMSE (m) against {LABEL[truth]} as the truth', ha='center', fontsize=SMALL, color='#444')
name = f'fig_ranking_{truth}' + ('_null' if with_null else '')
save(fig, name)

print(f'saved {name}; truth = {LABEL[truth]}; numbers in the figure are RMSE (m)')
for key, lab in COLS:
    print(f'{lab.replace(chr(10), " "):28}', ', '.join(f'{LABEL[m]} {rmse[key][m]:.1f}' for m in order[key]))
