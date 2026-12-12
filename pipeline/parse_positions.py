"""Parse a DFL positions_raw_observed XML file into one compact .npz per match (streaming, regex based).

Output arrays per FrameSet (game section x person): frame numbers N, X, Y, S (speed), A (acceleration),
the timestamp of the first frame (T0);
the ball frameset also carries Z, BallPossession and BallStatus.
Usage: python parse_positions.py POSITIONS.xml OUT.npz
"""
import re
import sys
import numpy as np

FS = re.compile(rb'<FrameSet GameSection="(\w+)" MatchId="([\w-]+)" TeamId="([\w-]+)" PersonId="([\w-]+)"')
NUM = re.compile(rb' (\w+)="([^"]*)"')


def parse(path):
    sets, cur, rows = [], None, None
    with open(path, 'rb') as fh:
        for line in fh:
            if line.startswith(b'<Frame '):
                rows.append(line)
            elif line.startswith(b'<FrameSet'):
                m = FS.match(line)
                cur = [x.decode() for x in m.groups()]
                rows = []
            elif line.startswith(b'</FrameSet') and cur is not None:
                sets.append((cur, rows))
                cur = None
    out = {}
    meta = []
    for i, ((section, mid, team, pid), rows) in enumerate(sets):
        first = dict(NUM.findall(rows[0]))
        out[f's{i}_T0'] = np.array(first[b'T'].decode())
        keys = [k for k in first if k != b'T']
        cols = {k: np.empty(len(rows), np.float64) for k in keys}
        for j, r in enumerate(rows):
            d = dict(NUM.findall(r))
            for k in keys:
                cols[k][j] = float(d.get(k, b'nan'))
        for k in keys:
            out[f's{i}_{k.decode()}'] = cols[k]
        meta.append((section, mid, team, pid))
    out['meta'] = np.array(meta)
    return out


if __name__ == '__main__':
    np.savez_compressed(sys.argv[2], **parse(sys.argv[1]))
    print('saved', sys.argv[2])
