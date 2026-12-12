"""Honest check with the course's own programs: train on the five other matches, then run the kit's
ingestion.py and scoring.py on the public match (which the model has never seen).

    python tools/official_heldout.py --features WORK/features --kit KIT --public PUBLIC_DATA [--swap-features WORK/features_swap]

Writes results/official_scorer_public_match_heldout.json. Its numbers should equal the leave-one-match-out
result for J03WMX in results/lomo_results.json (they are the same experiment run through Codabench's code).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PUBLIC_MATCH = 'J03WMX'


def main(a):
    work = tempfile.mkdtemp(prefix='f4e_heldout_')
    sub = os.path.join(work, 'submission')
    shutil.copytree(os.path.join(REPO, 'submission'), sub, ignore=shutil.ignore_patterns('__pycache__'))
    subprocess.run([sys.executable, os.path.join(REPO, 'pipeline', 'train.py'), '--features', a.features, '--submission', sub,
                    '--exclude', PUBLIC_MATCH] + (['--swap-features', a.swap_features] if a.swap_features else []), check=True)
    out = os.path.join(work, 'out'); os.makedirs(out + '/pred'); os.makedirs(out + '/score')
    env = {'PATH': '/usr/bin:/bin', 'HOME': work, 'OMP_NUM_THREADS': '1'}
    subprocess.run([sys.executable, os.path.join(a.kit, 'ingestion_program', 'ingestion.py'), '--input-dir', a.public,
                    '--submission-dir', sub, '--output-dir', out + '/pred'], check=True, env=env, cwd=work)
    subprocess.run([sys.executable, os.path.join(a.kit, 'scoring_program', 'scoring.py'), '--reference-dir',
                    os.path.join(a.public, 'reference'), '--prediction-dir', out + '/pred', '--output-dir', out + '/score'],
                   check=True, env=env, cwd=work)
    scores = json.load(open(out + '/score/scores.json'))
    info = json.load(open(os.path.join(sub, 'training.json')))
    res = dict(scores, note=f'model trained without {PUBLIC_MATCH} (on {", ".join(info["matches"])}), scored by the kit '
               'ingestion.py and scoring.py on the public data', control_shrink=info.get('control_shrink'),
               control_team_swap=info.get('control_team_swap', False))
    dst = os.path.join(REPO, 'results', 'official_scorer_public_match_heldout.json')
    with open(dst, 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(scores, indent=2))
    shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', required=True); p.add_argument('--kit', required=True); p.add_argument('--public', required=True)
    p.add_argument('--swap-features', help='feature tables with home and away exchanged (extract_features.py --swap)')
    main(p.parse_args())
