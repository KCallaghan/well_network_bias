"""
style.py — Shared settings and helpers for the figure scripts (18 and 20–26).

Figures are drawn at the size they are printed, so font sizes are real: 8 pt, 7 pt for tick labels,
legends and annotations. Insert the PDFs at 100 %; scaling them down scales the text too.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from config import FIGS

FULL, COLUMN = 7.0, 3.5     # figure widths (inches): full page, one column
SMALL = 7                   # pt; smallest text used
PNG_DPI = 300
PDF_DPI = 600               # only affects the raster maps; text, lines and bars stay vector

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': SMALL, 'ytick.labelsize': SMALL, 'legend.fontsize': SMALL,
                     'legend.frameon': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888',
                     'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444',
                     'pdf.fonttype': 42})     # 42 = embed TrueType fonts
DESIGN = {'wells': '#f47230', 'random': '#257de0', 'grid': '#00b894'}
DESIGN_LABEL = {'wells': 'Real well locations', 'random': 'Random points', 'grid': 'Regular grid'}
LABEL = {'Zell2020': 'Zell', 'Fan2017': 'Fan', 'WTM2025': 'WTM',
         'G3M': 'G³M', 'Reinecke2024ens': 'Reinecke ensemble', 'JanssenV3_ML': 'Janssen ML',
         'Ma2026_ML': 'Ma ML', 'Null_10m': '10 m null'}


def save(fig, name):
    """FIGS/name.png (preview) and FIGS/name.pdf (paper), both at the figure's print size."""
    fig.savefig(FIGS + name + '.png', dpi=PNG_DPI)
    fig.savefig(FIGS + name + '.pdf', dpi=PDF_DPI)
    plt.close(fig)


def lonlat_axes(ax, G, lons=range(-120, -69, 10), lats=range(25, 50, 5), pad=8):
    """Latitude/longitude lines and tick labels on an imshow of a 5 km grid array.

    The grid is Albers, so meridians and parallels are curved; each one is labelled where it
    crosses the bottom (longitude) or left (latitude) edge. The view is cropped to the land
    (G['valid']) plus `pad` cells."""
    from pyproj import Transformer
    tr = Transformer.from_crs('EPSG:4326', str(G['crs']), always_xy=True)
    dx, _, x0, _, dy, y0 = G['transform'][:6]
    i, j = np.where(G['valid'])
    left, right, bottom, top = j.min() - pad, j.max() + pad, i.max() + pad, i.min() - pad

    def line(lon, lat):                       # array coordinates; the centre of cell (0, 0) is (0, 0)
        x, y = tr.transform(lon, lat)
        c, r = (np.asarray(x) - x0) / dx - 0.5, (np.asarray(y) - y0) / dy - 0.5
        ax.plot(c, r, color='#333', lw=0.35, alpha=0.35, scalex=False, scaley=False)
        return c, r

    xt, yt, n = [], [], 400
    for lon in lons:
        c, r = line(np.full(n, float(lon)), np.linspace(15, 60, n))
        xt.append(np.interp(-bottom, -r, c))  # r falls as latitude rises, so -r is increasing
    for lat in lats:
        c, r = line(np.linspace(-140, -55, n), np.full(n, float(lat)))
        yt.append(np.interp(left, c, r))
    xk = [(p, f'{-v}°W') for p, v in zip(xt, lons) if left < p < right]
    yk = [(p, f'{v}°N') for p, v in zip(yt, lats) if top < p < bottom]
    ax.set_xticks(*zip(*xk)); ax.set_yticks(*zip(*yk))
    ax.set_xlim(left, right); ax.set_ylim(bottom, top)
    ax.tick_params(length=2, pad=2)
    ax.spines[['top', 'right']].set_visible(True)
