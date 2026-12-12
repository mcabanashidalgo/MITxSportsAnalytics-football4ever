"""Football 4Ever final deliverables - visual identity (December redo)."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arc, Polygon, FancyBboxPatch
from matplotlib import font_manager as fm

os.environ.setdefault('F4E_DATA', '../../../data')
sys.path.insert(0, '../..')          # geometry helpers (exact clipped Voronoi)
import kit as K  # noqa: E402

RES = '../../../results'
OUT = '../figures/out/'
R = lambda n: json.load(open(f'{RES}/{n}'))

# palette
PANEL, PANEL2, PLINE = '#14181D', '#1D232A', '#38414B'
PT, PS, PM = '#EDF0F3', '#A7B0BA', '#6E7883'
HOME, AWAY = '#E63B60', '#2EC4F1'
HOMECELL, AWAYCELL = '#5A1F2E', '#164B5E'
MODEL, HILITE, GUESS = '#B6F24A', '#FFD23F', '#8A94A0'
INK, INK2, RULE, OLIVE = '#111418', '#4B5563', '#E3E6EA', '#4E7A0E'

plt.rcParams.update({'font.family': 'Fira Sans', 'font.size': 10, 'axes.edgecolor': PLINE, 'axes.labelcolor': PS,
                     'xtick.color': PS, 'ytick.color': PS, 'text.color': PT, 'savefig.facecolor': PANEL,
                     'axes.facecolor': PANEL, 'figure.facecolor': PANEL})
HEAD = 'Anton'


def clean(ax, grid=True):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=8.5, colors=PS)
    if grid:
        ax.grid(axis='y', color=PLINE, lw=0.6, alpha=0.7); ax.set_axisbelow(True)


def pitch(ax, line=PLINE, lw=1.1, fill=PANEL2, z=1):
    if fill:
        ax.add_patch(Rectangle((-52.5, -34), 105, 68, fc=fill, ec='none', zorder=0))
    kw = dict(color=line, lw=lw, zorder=z, solid_capstyle='round')
    ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], **kw); ax.plot([0, 0], [-34, 34], **kw)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, ec=line, lw=lw, zorder=z))
    for s in (-1, 1):
        x = 52.5 * s
        ax.plot([x, x - 16.5 * s, x - 16.5 * s, x], [-20.16, -20.16, 20.16, 20.16], **kw)
        ax.plot([x, x - 5.5 * s, x - 5.5 * s, x], [-9.16, -9.16, 9.16, 9.16], **kw)
    ax.set_xlim(-54, 54); ax.set_ylim(-35.5, 35.5); ax.set_aspect('equal'); ax.axis('off')


def save(fig, name, dpi=300):
    fig.savefig(OUT + name, dpi=dpi, facecolor=fig.get_facecolor()); plt.close(fig)
