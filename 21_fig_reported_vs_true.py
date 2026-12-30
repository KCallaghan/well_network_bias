"""
21_fig_reported_vs_true.py — Reported vs true RMSE for every pair of maps. Run after 11 and 14.

RMSE reported at all wells vs true RMSE over all land, for every Truth|Candidate pair of maps
at 5 km (pairs of physical maps, and pairs with an ML map) and at 30". 
The medians of the random 1,000-point samples are the fair-sampling reference. 
Points below the 1:1 line: wells make models look better than they are
(all points when every well counts once; with 'cells', WTM vs Ma at 5 km is on the line).
The 10 m null model is left out. RMSE does not depend on which map of a pair is the truth,
so the two directions of a pair fall on the same point.
Usage   python3 21_fig_reported_vs_true.py [cells] 
          cells      count every grid cell that holds a well once ('wells_declustered') instead of
                     every well once ('wells_all'). 
Inputs  WORK/results.json, results30.json
Output  FIGS/fig_reported_vs_true or fig_reported_vs_true_cells (.png and .pdf), one column wide. 
No title in the figure; the numbers a caption needs are printed.
"""
from config import WORK
from style import plt, save, COLUMN
import json
import sys
import numpy as np

args = set(sys.argv[1:])
if args - {'cells'}:
    sys.exit('usage: python3 21_fig_reported_vs_true.py [cells]')
cells = 'cells' in args
score = 'wells_declustered' if cells else 'wells_all'
r5, r30 = (json.load(open(WORK + f + '.json')) for f in ('results', 'results30'))
pairs = lambda R: [v for k, v in R.items() if '|' in k and v['cand_kind'] != 'null']
physical = lambda v: v['truth_kind'] == v['cand_kind'] == 'physical'
groups = [([v for v in pairs(r5) if physical(v)], 'o', '#f47230', 'Physical map pairs, 5 km'),
          ([v for v in pairs(r5) if not physical(v)], 'v', '#d4a017', 'Pairs with an ML map, 5 km'),
          (pairs(r30), 's', '#a8410c', 'All map pairs, 30″')]
RANDOM = dict(s=15, facecolor='white', edgecolor='#9a9a9a', lw=0.8)

fig = plt.figure(figsize=(COLUMN, 4.15))
H = fig.get_figheight()
a = fig.add_axes([0.13, 1 - 2.98 / H, 2.88 / COLUMN, 2.88 / H])      # square panel, legend below
stats = []; shown = []
for P, mk, col, lab in groups:
    t = np.array([v['true']['rmse'] for v in P]); w = np.array([v[score]['rmse'] for v in P])
    rnd = np.array([np.median(v['random_1000']['rmse']) for v in P])
    a.scatter(t, rnd, zorder=2, **RANDOM)
    a.scatter(t, w, s=20, color=col, marker=mk, edgecolor='white', lw=0.5, zorder=3, label=lab)
    shown += [t, w, rnd]; stats.append((lab, w / t)); stats.append(('  random 1,000 points', rnd / t))

a.scatter([], [], label='Random 1,000 points (median)', **RANDOM)
shown = np.concatenate(shown)
lim = [10 if shown.min() >= 10 else shown.min() * 0.9, 200 if shown.max() <= 200 else shown.max() * 1.1]   # 10–200 m, wider if needed
ticks = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if lim[0] <= v <= lim[1]]
a.plot(lim, lim, color='#bbb', lw=0.8, zorder=1, label='1:1 line')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(lim); a.set_ylim(lim)
a.set_xticks(ticks, [str(v) for v in ticks]); a.set_yticks(ticks, [str(v) for v in ticks]); a.minorticks_off()
a.set_xlabel('True RMSE over all land (m)'); a.set_ylabel('RMSE at well cells (m)' if cells else 'Reported RMSE (m)', labelpad=1)
fig.legend(*a.get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(0.1, 0.0), borderaxespad=0.2)
name = 'fig_reported_vs_true' + ('_cells' if cells else '')
save(fig, name)

print(f'plotted RMSE values: {shown.min():.1f} to {shown.max():.1f} m')
print(f'saved {name}; RMSE at {"well cells" if cells else "all wells"} / true RMSE (n counts both directions of each map pair):')
for lab, q in stats:
    print(f'{lab:28} n={len(q):2d}  median {np.median(q):.2f}  range {q.min():.2f}-{q.max():.2f}')
