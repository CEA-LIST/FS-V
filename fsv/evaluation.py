"""Evaluation of one victim on a folder of images with the model's own test
pipeline (MMEngine Runner), as in the research code.

Metrics (COCO val2017):
  det   bbox mAR@1000 (`coco/bbox_AR@1000`, Tables 1-2), plus the empty-image
        rate and mean number of detections per image at score thresholds
        (`vanish/...`, Appendix J uses 0.3)
  inst  mask mAP (`coco/segm_mAP`, the numbers printed in Table 3a) and mask
        mAR@1000 (`coco/segm_AR@1000`)
  pano  RQ (`coco_panoptic/RQ`, Table 3b)
  pose  keypoint AR (`coco/AR`, Table 3c)

Run as a module, one victim per process (MMEngine keeps global state):
    python -m fsv.evaluation --victim yolov3 --images DIR --out DIR
"""
import argparse
import json
import os
from pathlib import Path

from .data import annotations_for
from .models import MMPOSE_ROOT, MODEL_ZOO, checkpoint_path, config_path, ensure_projects_importable

ANNOTATIONS = {
    'det': 'annotations/instances_val2017.json',
    'inst': 'annotations/instances_val2017.json',
    'pano': 'annotations/panoptic_val2017.json',
    'pose': 'annotations/person_keypoints_val2017.json',
}
PANOPTIC_PNGS = 'annotations/panoptic_val2017'
VANISH_THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
_AR_ITEMS = ['mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l',
             'AR@100', 'AR@300', 'AR@1000', 'AR_s@1000', 'AR_m@1000', 'AR_l@1000']


def _register_vanishing_metric():
    import torch
    from mmengine.evaluator import BaseMetric
    from mmdet.registry import METRICS

    if 'VanishingMetric' in METRICS.module_dict:
        return

    @METRICS.register_module()
    class VanishingMetric(BaseMetric):
        """Empty-image rate (%) and mean number of detections per image, for
        detections with score >= threshold."""
        default_prefix = 'vanish'

        def __init__(self, thresholds=VANISH_THRESHOLDS, **kwargs):
            super().__init__(**kwargs)
            self.thresholds = tuple(float(t) for t in thresholds)

        def process(self, data_batch, data_samples):
            for sample in data_samples:
                scores = sample['pred_instances']['scores']
                scores = scores if isinstance(scores, torch.Tensor) else torch.as_tensor(scores)
                self.results.append([int((scores >= t).sum()) for t in self.thresholds])

        def compute_metrics(self, results):
            n = len(results)
            out = {}
            for i, t in enumerate(self.thresholds):
                counts = [r[i] for r in results]
                out[f'empty_image_rate@{t}'] = 100.0 * sum(c == 0 for c in counts) / n
                out[f'mean_detections@{t}'] = sum(counts) / n
            return out


def build_config(victim, images, coco_root, work_dir, subset=False):
    from mmengine.config import Config

    task = MODEL_ZOO[victim]['task']
    coco_root, work_dir = Path(coco_root), Path(work_dir)
    ann = annotations_for(coco_root / ANNOTATIONS[task], images, work_dir / 'annotations.json', subset)

    cfg = Config.fromfile(str(config_path(victim)))
    cfg.work_dir = str(work_dir)
    cfg.load_from = str(checkpoint_path(victim))
    cfg.launcher = 'none'
    # some configs (ViTDet) log to TensorBoard: keep only the local backend (no extra dependency)
    if cfg.get('visualizer') is not None:
        cfg.visualizer.vis_backends = [dict(type='LocalVisBackend')]
    ds = cfg.test_dataloader.dataset
    ds.data_root = str(images)
    ds.ann_file = ann
    ds.data_prefix = dict(img='')
    cfg.test_dataloader.sampler = dict(type='DefaultSampler', shuffle=False)

    if task == 'det':
        ds.type = 'CocoDataset'
        cfg.test_evaluator = [dict(type='CocoMetric', ann_file=ann, metric='bbox', metric_items=_AR_ITEMS),
                              dict(type='VanishingMetric')]
    elif task == 'inst':
        cfg.test_evaluator = dict(type='CocoMetric', ann_file=ann, metric=['bbox', 'segm'],
                                  metric_items=_AR_ITEMS)
    elif task == 'pano':
        cfg.test_evaluator = dict(type='CocoPanopticMetric', ann_file=ann,
                                  seg_prefix=str(coco_root / PANOPTIC_PNGS))
    else:  # pose: the config's own CocoMetric, on ground-truth person boxes
        evals = cfg.test_evaluator if isinstance(cfg.test_evaluator, list) else [cfg.test_evaluator]
        for e in evals:
            if 'ann_file' in e:
                e['ann_file'] = ann
        cfg.test_evaluator = evals
        if 'bbox_file' in ds:
            ds.bbox_file = ''
        ds.test_mode = True
    return cfg


def evaluate(victim, images, coco_root, work_dir, subset=False):
    """Metrics of one victim on a folder of images; also written to <work_dir>/metrics.json."""
    from mmengine.runner import Runner

    images, work_dir = Path(images).resolve(), Path(work_dir).resolve()
    coco_root = Path(coco_root).resolve()
    ensure_projects_importable()
    if MODEL_ZOO[victim]['framework'] == 'mmpose':
        from mmpose.utils import register_all_modules
        os.chdir(MMPOSE_ROOT)
    else:
        from mmdet.utils import register_all_modules
        _register_vanishing_metric()
    register_all_modules()
    cfg = build_config(victim, images, coco_root, work_dir, subset)
    metrics = Runner.from_cfg(cfg).test()
    metrics = {k: float(v) for k, v in metrics.items()}
    (work_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--victim', required=True, choices=list(MODEL_ZOO))
    p.add_argument('--images', required=True)
    p.add_argument('--coco_root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--subset', action='store_true')
    a = p.parse_args()
    evaluate(a.victim, a.images, a.coco_root, a.out, a.subset)
