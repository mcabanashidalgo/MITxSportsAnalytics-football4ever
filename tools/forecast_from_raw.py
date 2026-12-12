"""From the raw DFL XML files straight to every forecast for any moment of a match - one command.

    python tools/forecast_from_raw.py --raw RAW_XML_DIR --match J03WMX --half firstHalf --clock 28:53 [--card card.png]

Step 1 (first time per match, ~1 minute): rebuild the match in the exact Codabench format from its three raw files
(matchinformation, events_raw, positions_raw_observed) with pipeline/build_dataset.py, cached in --work.
Step 2: run the submission's three models on the Codabench history prefix at that moment (tools/predict.py): possession
for the next 40 s, pitch control for the next 40 s, shot / foul within 30 s with the points-rule call, corner and shot
for the team on the ball, all next to what really happened.
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True, help='folder with the DFL XML files')
    ap.add_argument('--match', required=True, help='DFL match id, e.g. J03WMX')
    ap.add_argument('--half', default='firstHalf', choices=['firstHalf', 'secondHalf'])
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument('--clock', help='mm:ss of the half'); g.add_argument('--frame', type=int)
    ap.add_argument('--work', default=os.path.join(REPO, '..', 'work'), help='cache for parsed XML and rebuilt data')
    ap.add_argument('--weights', default=os.path.join(REPO, 'submission'))
    ap.add_argument('--card')
    a = ap.parse_args()
    data = os.path.join(a.work, 'data')
    if not os.path.exists(os.path.join(data, a.match, a.half + '.npz')):
        print(f'rebuilding {a.match} from raw XML ...', file=sys.stderr)
        subprocess.run([sys.executable, os.path.join(REPO, 'pipeline', 'build_dataset.py'), '--raw-xml-dir', a.raw,
                        '--parsed-dir', os.path.join(a.work, 'parsed'), '--out', data, '--matches', a.match], check=True)
    cmd = [sys.executable, os.path.join(REPO, 'tools', 'predict.py'), '--data', data, '--match', a.match, '--half', a.half, '--weights', a.weights]
    cmd += ['--clock', a.clock] if a.clock else ['--frame', str(a.frame)]
    if a.card:
        cmd += ['--card', a.card]
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == '__main__':
    main()
