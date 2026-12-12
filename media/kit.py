"""Shared drawing toolkit for the final visuals and the video (pitch-night design system)."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Arc
from scipy.spatial import Voronoi

sys.path.insert(0, os.path.join(REPO, 'pipeline'))
from voronoi_exact import _clip, FAR  # noqa: E402

NIGHT, NIGHT2, NIGHT3 = '#0B1F1A', '#12302A', '#1B3D35'
GRASS, LIME, GOLD = '#13955A', '#2BD47D', '#F4B400'
HOME, AWAY = '#E0525C', '#5AA0F2'
INK, SOFT, MUTE, LINE = '#EAF2EE', '#B9CCC4', '#7F978D', '#2C4A42'
PITCH_LINE = '#4E7166'
W, H, DPI = 1920, 1080, 100
plt.rcParams.update({'font.family': 'Inter', 'font.size': 14, 'axes.unicode_minus': False})
DATA = os.environ.get('F4E_DATA', os.path.join(REPO, '..', 'work', 'data'))
TEAMS = {'J03WMX': ('Köln', 'Bayern'), 'J03WOY': ('Düsseldorf', 'Rostock')}


def load(match, half):
    z = np.load(f'{DATA}/{match}/{half}.npz', allow_pickle=True)
    return {k: z[k] for k in ('home', 'away', 'ball', 'possession', 'control', 'time', 'active', 'event_type', 'event_time')}


def cells(home, away):
    """Clipped Voronoi polygons: list of (polygon, team) with team 1 home / 2 away."""
    h = home[np.isfinite(home).all(1)]; a = away[np.isfinite(away).all(1)]
    P = np.vstack([h, a, FAR]); v = Voronoi(P); out = []
    for i in range(len(h) + len(a)):
        poly = v.vertices[v.regions[v.point_region[i]]]
        c = poly.mean(0); poly = poly[np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))]
        out.append((_clip(poly), 1 if i < len(h) else 2))
    return out


def pitch(ax, line=PITCH_LINE, lw=1.6, fill=None):
    if fill:
        ax.add_patch(Rectangle((-52.5, -34), 105, 68, fc=fill, ec='none', zorder=0))
    kw = dict(fc='none', ec=line, lw=lw, zorder=3)
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, **kw))
    ax.plot([0, 0], [-34, 34], color=line, lw=lw, zorder=3)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * 52.5 - (16.5 if s > 0 else 0), -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((s * 52.5 - (5.5 if s > 0 else 0), -9.16), 5.5, 18.32, **kw))
        ax.add_patch(Arc((s * 41.5, 0), 18.3, 18.3, theta1=(128 if s > 0 else -52), theta2=(232 if s > 0 else 52), ec=line, lw=lw, zorder=3))
    ax.set_xlim(-54.5, 54.5); ax.set_ylim(-36, 36); ax.set_aspect('equal'); ax.axis('off')


def new_fig(bg=NIGHT):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=bg)
    return fig


def fig_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


class Encoder:
    """Pipe raw RGB frames into ffmpeg (H.264, CRF 18, veryfast, 30 fps); writes to tmp name, renames on success."""
    def __init__(self, path, fps=30):
        import os
        self.path, self.tmp = path, path[:-4] + '.tmp.mp4'
        self.p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
                                   '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-r', str(fps), self.tmp],
                                  stdin=subprocess.PIPE)
        self.os = os

    def write(self, rgb):
        self.p.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())

    def close(self):
        self.p.stdin.close(); rc = self.p.wait()
        if rc == 0:
            self.os.replace(self.tmp, self.path)
        else:
            raise RuntimeError(f'ffmpeg failed for {self.path}')


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)
