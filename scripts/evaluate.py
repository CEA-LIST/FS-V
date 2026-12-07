"""Evaluate the victims of a task on a folder of (adversarial or clean) images.

    uv run python scripts/evaluate.py --task det --images results/fsv_detr/advs

Tasks and reported metric (in %):
  det   mAR@1000 (+ empty-image rate and mean detections per image at score 0.3)
  inst  mask mAP (as printed in Table 3a) and mask mAR@1000
  pano  RQ
  pose  keypoint AR

Each victim runs in its own process; its metrics go to
<out>/<victim>/metrics.json and the summary to <out>/eval_<task>.json.
Default <out>: <images>/../eval (set --out for the clean images).
Victims already evaluated are skipped.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from fsv.models import MODEL_ZOO, VICTIMS  # noqa: E402

# metric key -> (column name, scale to %)
REPORTED = {
    'det': {'coco/bbox_AR@1000': ('mAR', 100), 'vanish/empty_image_rate@0.3': ('empty@0.3', 1),
            'vanish/mean_detections@0.3': ('dets@0.3', 1)},
    'inst': {'coco/segm_mAP': ('mask_mAP', 100), 'coco/segm_AR@1000': ('mask_mAR', 100)},
    'pano': {'coco_panoptic/RQ': ('RQ', 1)},
    'pose': {'coco/AR': ('AR', 100)},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=list(VICTIMS), default='det')
    p.add_argument('--images', required=True, help='folder of images (e.g. <out_dir>/advs, or data/coco/val2017)')
    p.add_argument('--victims', nargs='+', choices=list(MODEL_ZOO), help='default: all victims of the task')
    p.add_argument('--coco_root', default=str(REPO / 'data/coco'))
    p.add_argument('--out', help='output folder (default: <images>/../eval)')
    p.add_argument('--subset', action='store_true',
                   help='evaluate on the images present only (quick tests; the paper uses all 5000)')
    return p.parse_args()


def main():
    args = parse_args()
    images = Path(args.images).resolve()
    out = Path(args.out).resolve() if args.out else images.parent / 'eval'
    victims = args.victims or VICTIMS[args.task]
    summary = {}
    for v in victims:
        work = out / v
        if not (work / 'metrics.json').exists():
            print(f'=== {v}', flush=True)
            subprocess.run([sys.executable, '-m', 'fsv.evaluation', '--victim', v, '--images', str(images),
                            '--coco_root', str(Path(args.coco_root).resolve()), '--out', str(work)]
                           + (['--subset'] if args.subset else []),
                           cwd=REPO, check=True)
        metrics = json.loads((work / 'metrics.json').read_text())
        task = MODEL_ZOO[v]['task']
        summary[v] = {col: metrics[k] * s for k, (col, s) in REPORTED[task].items() if k in metrics}
        summary[v]['all'] = metrics

    path = out / f'eval_{args.task}.json'
    path.write_text(json.dumps(dict(images=str(images), results=summary), indent=2))
    cols = [c for c, _ in REPORTED[args.task].values()]
    print('\n| victim | ' + ' | '.join(cols) + ' |\n|---|' + '---|' * len(cols))
    for v, r in summary.items():
        print(f'| {v} | ' + ' | '.join(f'{r[c]:.1f}' if c in r else '-' for c in cols) + ' |')
    print(f'\nsaved to {path}')


if __name__ == '__main__':
    main()
