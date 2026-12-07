"""Print the paper's tables (markdown) from evaluated runs.

Expected layout (what the README commands produce):
    <results>/clean/eval/<victim>/metrics.json          clean images
    <results>/<method>_<surrogate>/eval/<victim>/metrics.json
with <method> fsv or togv. Missing runs are shown as '-'.

    uv run python scripts/make_tables.py --results results
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fsv.models import VICTIMS  # noqa: E402

NAMES = {'faster_rcnn': 'Faster R-CNN', 'convnext': 'Mask R-CNN (ConvNeXt)', 'fcos': 'FCOS',
         'sparse_rcnn': 'Sparse R-CNN', 'yolov3': 'YOLOv3', 'yolox': 'YOLOX', 'detr': 'DETR', 'dino': 'DINO',
         'swin': 'Mask R-CNN (Swin)', 'vitdet': 'ViTDet', 'cascade_mask': 'Cascade Mask',
         'mask2former_inst': 'Mask2Former', 'queryinst': 'QueryInst', 'mask2former_pan': 'Mask2Former',
         'maskformer': 'MaskFormer', 'panoptic_fpn': 'Panoptic FPN', 'cid': 'CID', 'dekr': 'DEKR',
         'hrnet': 'HRNetPose', 'rtmo': 'RTMO', 'rtmpose': 'RTMPose', 'vitpose': 'ViTPose', 'yoloxpose': 'YOLOX-Pose'}
METHODS = {'fsv': 'FS-V', 'togv': 'TOG-V'}
TABLE1_SURROGATES = ['faster_rcnn', 'yolov3', 'detr', 'swin']
APPJ_SURROGATES = ['faster_rcnn', 'yolov3', 'detr']
TABLE3 = {'inst': ['cascade_mask', 'mask2former_inst'], 'pano': ['mask2former_pan', 'panoptic_fpn'],
          'pose': ['dekr', 'vitpose']}
METRIC = {'det': 'mAR', 'inst': 'mask_mAP', 'pano': 'RQ', 'pose': 'AR'}


# metric key -> (column, scale to %)
REPORTED = {
    'det': {'coco/bbox_AR@1000': ('mAR', 100), 'vanish/empty_image_rate@0.3': ('empty@0.3', 1),
            'vanish/mean_detections@0.3': ('dets@0.3', 1)},
    'inst': {'coco/segm_mAP': ('mask_mAP', 100), 'coco/segm_AR@1000': ('mask_mAR', 100)},
    'pano': {'coco_panoptic/RQ': ('RQ', 1)},
    'pose': {'coco/AR': ('AR', 100)},
}


def load(results, run, task):
    """{victim: {column: value}} from <run>/eval/<victim>/metrics.json (None if no victim evaluated)."""
    out = {}
    for v in VICTIMS[task]:
        path = results / run / 'eval' / v / 'metrics.json'
        if path.exists():
            m = json.loads(path.read_text())
            out[v] = {col: m[k] * s for k, (col, s) in REPORTED[task].items() if k in m}
    return out or None


def row(res, victims, col, surrogate=None):
    vals = [res[v][col] if res and v in res and col in res[v] else None for v in victims]
    bb = [x for v, x in zip(victims, vals) if x is not None and v != surrogate]
    mean = np.mean(bb) if res and len(bb) == len(victims) - (surrogate in victims) else None
    return ' | '.join('-' if x is None else f'{x:.1f}' for x in vals + [mean])


def header(victims, first):
    return (f'| {first} | ' + ' | '.join(NAMES[v] for v in victims) + ' | black-box mean |\n'
            '|---|' + '---|' * (len(victims) + 1))


def matrix(results, task, rows, col, title):
    victims = VICTIMS[task]
    print(f'\n### {title}\n')
    print(header(victims, 'surrogate / attack'))
    clean = load(results, 'clean', task)
    print(f'| clean | {row(clean, victims, col)} |')
    for surrogate, method in rows:
        res = load(results, f'{method}_{surrogate}', task)
        print(f'| {NAMES[surrogate]} / {METHODS[method]} | {row(res, victims, col, surrogate)} |')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default='results')
    results = Path(p.parse_args().results)

    matrix(results, 'det', [(s, m) for s in TABLE1_SURROGATES for m in ('fsv', 'togv')], 'mAR',
           'Table 1: FS-V vs TOG-V, object detection (mAR@1000, %)')
    matrix(results, 'det', [(s, 'fsv') for s in VICTIMS['det']], 'mAR',
           'Table 2: FS-V from every surrogate, object detection (mAR@1000, %)')
    for task, title in [('inst', 'Table 3a: instance segmentation (mask mAP, %)'),
                        ('pano', 'Table 3b: panoptic segmentation (RQ, %)'),
                        ('pose', 'Table 3c: pose estimation (keypoint AR, %)')]:
        matrix(results, task, [(s, 'fsv') for s in TABLE3[task]], METRIC[task], title)
    matrix(results, 'inst', [(s, 'fsv') for s in TABLE3['inst']], 'mask_mAR',
           'Table 3a with mask mAR@1000 (%)')
    rows_j = [(s, m) for s in APPJ_SURROGATES for m in ('fsv', 'togv')]
    matrix(results, 'det', rows_j, 'empty@0.3', 'Appendix J (a): empty-image rate (%, score >= 0.3)')
    matrix(results, 'det', rows_j, 'dets@0.3', 'Appendix J (b): mean detections per image (score >= 0.3)')


if __name__ == '__main__':
    main()
