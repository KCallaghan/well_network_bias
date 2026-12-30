"""
25_fig_rank_ratio.py — Two-panel figure for real wells. Run after 17.

Default: the usual score counts every 5 km well cell once (median observation per cell,
'declustered'). With 'wells', every well counts once instead.

(a) Ranking of the seven maps under the usual score vs reweighted to the land
    (main weights: gradient boosting, all covariates, 99% cap), with each map's RMSE (m)
    beside its name; lines of maps that change rank are coloured. 
(b) RMSE under the usual score vs reweighted, with 95% block-bootstrap intervals and
    the ratio reweighted / usual score. 

Usage   python3 25_fig_rank_ratio.py [wells]
Input   WORK/robust_results.json
Output  FIGS/fig_rank_ratio[_wells] (.png and .pdf), full page width, no title
"""
from config import WORK
from style import plt, save, FULL, SMALL, LABEL
import json
import sys

if set(sys.argv[1:]) - {'wells'}:
    sys.exit('usage: python3 25_fig_rank_ratio.py [wells]')
wells = 'wells' in sys.argv[1:]

rb = json.load(open(WORK + 'robust_results.json'))
main = rb['configs']['hgb|main|cap0.99']
ww = rb['well_weighted'] if wells else rb['declustered']; rw = main['rmse']; bs = rb['bootstrap']; LK = 'well' if wells else 'decl'      # bootstrap key of the usual score
LEFT = 'Each well once' if wells else 'Each well cell once'
order_l = sorted(ww, key=ww.get); order_r = sorted(rw, key=rw.get)
WELL, DARK, SAME = '#f47230', '#191919', '#b5b5b5'

fig = plt.figure(figsize=(FULL, 2.9))
a = fig.add_axes([0.195, 0.10, 0.10, 0.72])     # slope chart; names sit outside on both sides
b = fig.add_axes([0.71, 0.22, 0.22, 0.60])

# (a) ranking change
for m in order_l:
    y0, y1 = order_l.index(m) + 1, order_r.index(m) + 1; moved = y0 != y1
    a.plot([0, 1], [y0, y1], color=WELL if moved else SAME, lw=1.6 if moved else 1.0, marker='o', ms=3.5,
           zorder=3 if moved else 2, clip_on=False)
    col = '#222' if moved else '#555'
    a.text(-0.12, y0, f'{LABEL[m]}  {ww[m]:.1f}', ha='right', va='center', fontsize=SMALL, color=col)
    a.text(1.12, y1, f'{rw[m]:.1f}  {LABEL[m]}', ha='left', va='center', fontsize=SMALL, color=col)
a.set_xlim(0, 1); a.set_ylim(len(order_l) + 0.5, 0.5)
a.set_xticks([0, 1], [LEFT.replace(' once', '\nonce'), 'Reweighted\nto land'])
a.xaxis.tick_top(); a.set_yticks([])
for s in ('left', 'bottom', 'top', 'right'):
    a.spines[s].set_visible(False)
a.tick_params(axis='x', length=0, labelsize=SMALL)
fig.text(0.01, 0.95, '(a)', fontsize=8)
fig.text(0.01, 0.02, 'Numbers: RMSE (m)', fontsize=SMALL, color='#555')

# (b) RMSE with bootstrap intervals, in the order of each well once
for y, m in enumerate(order_l):
    b.plot([ww[m], rw[m]], [y, y], color='#ddd', lw=1.5, zorder=1)
    for val, key, col, lab in ((ww[m], LK, WELL, LEFT), (rw[m], 'rew', DARK, 'Reweighted to land')):
        b.errorbar(val, y, xerr=[[val - bs[key][m][0]], [bs[key][m][1] - val]], fmt='o', color=col, ms=4.5, lw=0.9,
                   zorder=3, label=lab if y == 0 else None)
    b.text(max(bs['rew'][m][1], bs[LK][m][1]) * 1.02, y, f'×{rw[m] / ww[m]:.2f}', va='center', fontsize=SMALL, color='#444')
b.set_yticks(range(len(order_l)), [LABEL[m] for m in order_l]); b.invert_yaxis()
b.set_xlabel('RMSE against observed\nlong-term median WTD (m)')
b.legend(loc='lower left', bbox_to_anchor=(-0.55, 1.0), ncol=2, borderaxespad=0.2, handletextpad=0.2, columnspacing=0.8)
xmax = max(max(bs['rew'][m][1], bs[LK][m][1]) for m in order_l); b.set_xlim(0, xmax * 1.22)
fig.text(0.535, 0.95, '(b)', fontsize=8)

name = 'fig_rank_ratio' + ('_wells' if wells else '')
save(fig, name)
print('saved', name)
print(f'rank, {LEFT.lower():19s}:', ', '.join(f'{LABEL[m]} {ww[m]:.1f}' for m in order_l))
print('rank, reweighted          :', ', '.join(f'{LABEL[m]} {rw[m]:.1f}' for m in order_r))
print(f'reweighted / {LEFT.lower()}:', ', '.join(f'{LABEL[m]} {rw[m] / ww[m]:.2f}' for m in order_l))
