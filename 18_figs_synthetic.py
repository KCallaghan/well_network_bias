"""
18_figs_synthetic.py — 2 Figures from the 5 km synthetic test. Run after 11.

Fig 1  Sampled RMSE (config.R draws of 1,000 sites) for wells, random and grid designs, with
       the true RMSE, for three Truth|Candidate pairs (PAIRS below).
Fig 2  (a) |G³M − Zell| in every cell (true error with Zell as truth), (b) wells per 5 km cell.

Output  FIGS/fig_rmse_distributions, fig_error_and_wells_map (.png and .pdf each)
The figures carry no titles; the numbers a caption needs are printed.
"""
from config import WORK
from common import load_grid
from style import plt, save, lonlat_axes, FULL, DESIGN, DESIGN_LABEL, LABEL
import json
import numpy as np
from matplotlib.colors import LogNorm

PAIRS = ['Zell2020|G3M', 'Zell2020|JanssenV3_ML', 'Ma2026_ML|Fan2017']
r = json.load(open(WORK + 'results.json'))
G = load_grid(); valid = G['valid']

# --- Fig 1 ---
fig, ax = plt.subplots(1, len(PAIRS), figsize=(FULL, 2.5))
for a, p, s in zip(ax, PAIRS, 'abc'):
    t, c = p.split('|'); v = r[p]
    allv = np.concatenate([v[f'{d}_1000']['rmse'] for d in DESIGN] + [[v['true']['rmse']]])
    b = np.linspace(allv.min() * 0.95, allv.max() * 1.02, 50)
    for d, col in DESIGN.items():
        # the grid is an outline: it overlaps the random design, and the two stay distinct without colour
        kw = dict(histtype='step', color=col, linewidth=1.1) if d == 'grid' else dict(color=col, alpha=0.75)
        a.hist(v[f'{d}_1000']['rmse'], bins=b, label=DESIGN_LABEL[d], **kw)
    a.axvline(v['true']['rmse'], color='#191919', lw=1.2, ls='--', label='True RMSE')
    a.set_title(f'({s}) Truth: {LABEL[t]}\nCandidate: {LABEL[c]}', fontsize=7.5, loc='left')
    a.set_yticks([])
ax[1].set_xlabel('Estimated RMSE (m)')
h, l = ax[0].get_legend_handles_labels(); o = [l.index(k) for k in [*DESIGN_LABEL.values(), 'True RMSE']]
fig.legend([h[k] for k in o], [l[k] for k in o], loc='lower center', ncol=4)
fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, 'fig_rmse_distributions')

# --- Fig 2 ---
err = np.where(valid, np.abs(G['g3m'] - G['zell']), np.nan) #difference between Zell and G3M simulations
cnt = np.zeros(valid.shape); np.add.at(cnt, (G['wi'], G['wj']), 1); cnt = np.where(valid, cnt, np.nan)
blues = plt.get_cmap('Blues').copy(); blues.set_under('#e6e6e6'); blues.set_bad('white')
fig, ax = plt.subplots(1, 2, figsize=(FULL, 3.0), layout='constrained')
panels = [(np.maximum(err, 0.5), 'Oranges', LogNorm(0.5, 300), [1, 10, 100], '|G³M − Zell| (m)'),
          (np.where(cnt == 0, 0.5, cnt), blues, LogNorm(1, 300), [1, 10, 100], 'Wells per 5 km cell (gray: none)')]
for a, s, (z, cm, norm, ticks, lab) in zip(ax, 'ab', panels):
    im = a.imshow(z, cmap=cm, norm=norm, interpolation='nearest')
    lonlat_axes(a, G); a.set_title(f'({s})', loc='left')
    cb = fig.colorbar(im, ax=a, orientation='horizontal', shrink=0.8, aspect=30, label=lab)
    cb.set_ticks(ticks, labels=[str(k) for k in ticks])
save(fig, 'fig_error_and_wells_map')

