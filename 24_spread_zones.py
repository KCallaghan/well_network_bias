"""
24_spread_zones.py — How much do the seven WTD maps disagree with each other, where, and is it more
in cells without wells once land cover, aridity, relief and well density are taken into account?

Run after 12_ml_aoa.py and 23_representation.py (it reads rel_density.npy and, for a check, ml_extra.json).

Spread    Standard deviation (n − 1) of the maps' depths within one 5 km cell. Calculated twice:
          in metres, and in log depth, sign(d)·log10(|d|+1). No map is treated as the truth.
          In metres, spread grows with depth, because deep water tables leave more room to disagree.
          Log depth largely removes that, so read the two together.
Map sets  all seven maps, and the six without Reinecke (much deeper than the others, so it can
          dominate the spread in metres).
Cells     'with wells' = at least one synthetic-test (non-confined) well in the cell; 'without wells' = none.
Zones     land cover               dominant NLCD group (as in 15_real.py)
          aridity index            P / PET, config.AI_BREAKS (low = dry)
          relief                   SD of elevation in the cell, config.RELIEF_BREAKS
          relative well density    23_representation.py, same classes
          typical depth            median of the maps in the cell, config.DEPTH_BINS: compares cells with
                                   and without wells at similar depths
          aridity x relief         the 20 strata of 15_real.py (in the CSV only)

"Same mix of zones": mean spread without wells / mean spread with wells, first as it is, then after giving
the cells without wells the same share of each zone as the cells with wells. If the second ratio is close
to 1, the extra spread away from wells comes from the kind of land that lacks wells. If it stays near the
first ratio, cells without wells disagree more even within the same zone.

Outputs  WORK/spread_zones.csv      one row per map set, zone and cell group: cells, share of land, spread
                                    (median, quartiles, mean; metres and log), median depth of each map
         WORK/spread_zones.json     ratios without / with wells, as is and with the same mix of zones
         WORK/spread.npz            spread per cell, arrays <map set>_m and <map set>_log (NaN outside the domain)
         FIGS/fig_spread_map_*      map of the spread, (a) metres, (b) log depth
         FIGS/fig_spread_zones_*    spread by zone, cells with and without wells
         (* = all_seven or without_reinecke)
Runtime under 1 minute.
"""
from config import WORK, ALL_MAPS, LC_GROUPS, AI_BREAKS, RELIEF_BREAKS, DEPTH_BINS, DEPTH_LABELS
from common import load_grid, load_maps, load_features, slog, strata
from style import plt, save, lonlat_axes, FULL, SMALL, DESIGN
import json, os
import numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.lines import Line2D

DENSITY_CLASSES = [0.1, 0.5, 2, 10]          # keep the same as in 23_representation.py
MIN_CELLS = 30                               # groups with fewer cells get no spread statistics
MAP_SETS = {'all_seven': list(ALL_MAPS),
            'without_reinecke': [k for k in ALL_MAPS if k != 'Reinecke2024ens']}

G = load_grid(); F = load_features(); valid = G['valid']; h, w = valid.shape
maps = load_maps(G)
RD = np.load(WORK + 'rel_density.npy')
if RD.shape != valid.shape or not np.isfinite(RD[valid]).all():
    raise SystemExit('rel_density.npy does not match grid.npz: rerun 23_representation.py')
has_well = np.zeros((h, w), bool); has_well[G['wi'], G['wj']] = True  #well cells
hw = has_well[valid]
D = {k: M[valid].astype('f8') for k, M in maps.items()}   #WTD values for each simulation


def labels(br, unit=''):  #labels according to the breaks supplied as an argument
    return [f'< {br[0]:g}{unit}'] + [f'{a:g}–{b:g}{unit}' for a, b in zip(br[:-1], br[1:])] + [f'> {br[-1]:g}{unit}']


# --- Zones: name -> (class of every valid cell, class labels) ---
ab, rb, st = strata(F)
ai_l, re_l = labels(AI_BREAKS), labels(RELIEF_BREAKS, ' m')
ZONES = {  #dictionary of the zone types (assign each land cell to a category, and label the categories)
    'Land cover': (np.argmax(np.stack([F['lc_' + g][valid] for g in LC_GROUPS], -1), -1),
                   [g.capitalize() for g in LC_GROUPS]),
    'Aridity index': (ab[valid], ai_l),
    'Relief': (rb[valid], re_l),
    'Relative well density': (np.digitize(RD[valid], DENSITY_CLASSES), labels(DENSITY_CLASSES)),
    'Typical depth': None,                   # depends on the map set, filled in below
    'Aridity x relief': (st[valid], [f'aridity {a}, relief {r}' for a in ai_l for r in re_l])}
GROUPS = {'all cells': np.ones(len(hw), bool), 'with wells': hw, 'without wells': ~hw}

rows, out, fields = [], {}, {}
for tag, names in MAP_SETS.items():
    A = np.stack([D[k] for k in names])  #stack of simulation results 
    typical = np.median(A, 0)            #median of all simulated WTDs
    spread = {'m': A.std(0, ddof=1), 'log': slog(A).std(0, ddof=1)}  #standard deviation of simulations
    for u, s in spread.items():
        f = np.full((h, w), np.nan, 'f4'); f[valid] = s; fields[f'{tag}_{u}'] = f
    zones = {**ZONES, 'Typical depth': (np.digitize(typical, DEPTH_BINS[1:-1]), [l + ' m' for l in DEPTH_LABELS])}
    zones = {'All land': (np.zeros(len(hw), int), ['All land']), **zones}

    for zn, (c, labs) in zones.items():  #calculate disagreement within each zone
        for i, lab in enumerate(labs):
            for gn, g in GROUPS.items():
                m = (c == i) & g; n = int(m.sum())
                row = {'map_set': tag, 'zone_type': zn, 'zone': lab, 'cells': gn, 'n_cells': n,
                       'share_of_all_land': n / len(hw)}
                ok = n >= MIN_CELLS
                for u, s in spread.items():
                    q = np.percentile(s[m], [25, 50, 75]) if ok else [np.nan] * 3
                    row.update({f'spread_{u}_median': q[1], f'spread_{u}_25th_percentile': q[0],
                                f'spread_{u}_75th_percentile': q[2], f'spread_{u}_mean': s[m].mean() if ok else np.nan})
                row['typical_depth_m_median'] = np.median(typical[m]) if ok else np.nan
                row.update({f'median_depth_m_{k}': np.median(D[k][m]) if ok else np.nan for k in names})
                rows.append(row)

    # Ratio without / with wells, as is and with the same mix of zones
    o = {}
    for u, s in spread.items():  #compare disagreement in cells with and without wells
        o[u] = {'median_ratio': float(np.median(s[~hw]) / np.median(s[hw])),
                'mean_ratio_as_is': float(s[~hw].mean() / s[hw].mean()), 'mean_ratio_same_mix_of_zones': {}}
        for zn, (c, labs) in zones.items():
            if zn == 'All land':
                continue
            n1 = np.bincount(c[hw], minlength=len(labs)); n0 = np.bincount(c[~hw], minlength=len(labs))
            use = (n1 >= MIN_CELLS) & (n0 >= MIN_CELLS)          # zones that have enough cells of both kinds
            s1 = np.bincount(c[hw], s[hw], len(labs)); s0 = np.bincount(c[~hw], s[~hw], len(labs))
            share = n1[use] / n1[use].sum()
            o[u]['mean_ratio_same_mix_of_zones'][zn] = {
                'ratio': float((share * s0[use] / n0[use]).sum() / (share * s1[use] / n1[use]).sum()),
                'share_of_well_cells_used': float(n1[use].sum() / n1.sum())}
    out[tag] = o

T = pd.DataFrame(rows)
T.to_csv(WORK + 'spread_zones.csv', index=False, float_format='%.5g', encoding='utf-8-sig')
json.dump(out, open(WORK + 'spread_zones.json', 'w'), indent=1)
np.savez_compressed(WORK + 'spread.npz', **fields)

# --- Check against 12: the mean squared difference over all map pairs equals 2 x the mean variance ---
if os.path.exists(WORK + 'ml_extra.json'):
    E = json.load(open(WORK + 'ml_extra.json'))
    pair = [v['rmse'] for k, v in E.items() if k.startswith('agree_') and k.endswith('|well cells')]
    a, b = np.sqrt(np.mean(np.square(pair))), np.sqrt(2 * np.mean(fields['all_seven_m'][has_well & valid].astype('f8') ** 2))
    print(f'check, root-mean-square difference between maps in cells with wells: {b:.2f} m here, {a:.2f} m from '
          f'12_ml_aoa.py -> ' + ('match' if abs(a - b) < 0.01 * a else 'DO NOT MATCH: 12 was run on different maps, rerun it'))

# --- Printed summary ---
for tag, names in MAP_SETS.items():
    print(f'\n=== {tag} ({len(names)} maps): median spread (standard deviation among maps) ===')
    print(f"{'':38s}{'share of':>9s}{'metres':>18s}{'':>9s}{'log depth':>20s}")
    print(f"{'':38s}{'land':>9s}{'wells':>9s}{'no wells':>9s}{'ratio':>9s}{'wells':>11s}{'no wells':>9s}{'ratio':>9s}")
    P = T[(T.map_set == tag) & (T.zone_type != 'Aridity x relief')]
    for (zn, z), g in P.groupby(['zone_type', 'zone'], sort=False):
        g = g.set_index('cells'); v = lambda c, col: g.loc[c, col]
        name = z if zn == z else f'{zn}: {z}'
        line = f"{name:38s}{v('all cells', 'share_of_all_land'):9.1%}"
        for u, d, pad in (('m', 1, 9), ('log', 2, 11)):
            x, y = v('with wells', f'spread_{u}_median'), v('without wells', f'spread_{u}_median')
            line += f'{x:{pad}.{d}f}{y:9.{d}f}{y / x:9.2f}'
        print(line)
    print('Mean spread without wells / with wells:')
    for u, un in (('m', 'metres'), ('log', 'log depth')):
        o = out[tag][u]
        print(f"  {un:10s} as is {o['mean_ratio_as_is']:.2f};  same mix of  " +
              ', '.join(f"{zn.lower()} {v['ratio']:.2f}" for zn, v in o['mean_ratio_same_mix_of_zones'].items()))
print(f'\nnan = fewer than {MIN_CELLS} cells')

# --- Figures ---
seq = LinearSegmentedColormap.from_list('spread', ['#e4ecf4', '#9cc3e6', '#2a6fb5', '#0b2c5c'])
M_BOUNDS = [0, 2, 5, 10, 20, 50, 100, 1e9]
LOG_BOUNDS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1e9]
STYLE = {'with wells': dict(color=DESIGN['wells'], marker='o'), 'without wells': dict(color='#444444', marker='s')}
SHOWN = ['All land', 'Land cover', 'Aridity index', 'Relief', 'Relative well density', 'Typical depth']
HEAD = {'All land': '', 'Land cover': 'Dominant land cover', 'Aridity index': 'Aridity index, P / PET (low = dry)',
        'Relief': 'Relief (SD of elevation in the cell)', 'Relative well density': 'Relative well density (1 = in proportion to land)',
        'Typical depth': 'Typical depth (median of the maps)'}

for tag, names in MAP_SETS.items():
    # maps, same panel size and crop as fig_representation
    fig = plt.figure(figsize=(FULL, 2.9))
    for x0, u, b, ttl, cl in ((0.05, 'm', M_BOUNDS, '(a) Spread in metres', 'Standard deviation among maps (m)'),
                              (0.55, 'log', LOG_BOUNDS, '(b) Spread in log depth', 'Standard deviation among maps (log$_{10}$ depth)')):
        ax = fig.add_axes([x0, 0.17, 0.43, 0.77])
        im = ax.imshow(fields[f'{tag}_{u}'], cmap=seq, norm=BoundaryNorm(b, seq.N), interpolation='nearest')
        lonlat_axes(ax, G); ax.set_title(ttl, loc='left')
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.05, pad=0.09, ticks=b[1:-1], spacing='uniform')
        cb.ax.set_xticklabels([f'{t:g}' for t in b[1:-1]]); cb.ax.tick_params(labelsize=SMALL)
        cb.set_label(cl, fontsize=SMALL)
    save(fig, f'fig_spread_map_{tag}')

    # zones: median (marker) and middle half of the cells (line)
    P = T[(T.map_set == tag) & T.zone_type.isin(SHOWN)]
    y, ys, yl, heads = 0.0, {}, [], []
    for zn in SHOWN:
        if HEAD[zn]:
            y += 0.5; heads.append((y, HEAD[zn])); y += 1
        for z in P[P.zone_type == zn].zone.unique():
            g = P[(P.zone_type == zn) & (P.zone == z)].set_index('cells')
            if g.loc[['with wells', 'without wells'], 'n_cells'].max() < MIN_CELLS:
                continue                                     # nothing to draw
            ys[(zn, z)] = y; yl.append(f"{z} ({g.loc['all cells', 'share_of_all_land']:.1%})"); y += 1
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 0.19 * y + 0.9), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=1 - 0.5 / fig.get_figheight(), bottom=0.42 / fig.get_figheight(), wspace=0.06)
    for ax, u, ttl, xl in ((axs[0], 'm', '(a) Spread in metres', 'Standard deviation among maps (m, log scale)'),
                           (axs[1], 'log', '(b) Spread in log depth', 'Standard deviation among maps (log$_{10}$ depth)')):
        for r in P.itertuples():
            if r.cells == 'all cells' or r.n_cells < MIN_CELLS:
                continue
            yy = ys[(r.zone_type, r.zone)] + (-0.17 if r.cells == 'with wells' else 0.17); sty = STYLE[r.cells]
            ax.plot([getattr(r, f'spread_{u}_25th_percentile'), getattr(r, f'spread_{u}_75th_percentile')], [yy, yy],
                    color=sty['color'], lw=1.2, alpha=0.55, solid_capstyle='butt')
            ax.plot(getattr(r, f'spread_{u}_median'), yy, sty['marker'], color=sty['color'], ms=4, mec='white', mew=0.4)
        if u == 'm':
            ax.set_xscale('log'); ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}')
        else:
            ax.set_xlim(left=0)
        ax.grid(axis='x', color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
        ax.set_xlabel(xl); ax.set_title(ttl, loc='left'); ax.tick_params(axis='y', length=0)
    axs[0].set_yticks(list(ys.values()), yl); axs[0].set_ylim(y - 0.4, -0.7)
    for yy, t in heads:
        axs[0].text(-0.38, yy, t, transform=axs[0].get_yaxis_transform(), fontsize=SMALL, fontweight='bold',
                    va='center', color='#222', clip_on=False, bbox=dict(facecolor='white', edgecolor='none', pad=1))
    fig.legend(handles=[Line2D([], [], color=s['color'], marker=s['marker'], ms=4, lw=1.2, label=f'Cells {k}')
                        for k, s in STYLE.items()], loc='upper right', ncol=2, bbox_to_anchor=(0.99, 1.0))
    save(fig, f'fig_spread_zones_{tag}')
print('figures: ' + ', '.join(f'fig_spread_{k}_{t}' for t in MAP_SETS for k in ('map', 'zones')))
