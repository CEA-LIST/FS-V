"""Model zoo of the paper (OpenMMLab, COCO-pretrained), model loading, and the
preprocessing the attacks apply to the [0, 255] RGB adversarial image: each
model's own data_preprocessor (channel order, mean/std, padding).
"""
import os
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MMDET_ROOT = Path(os.environ.get('FSV_MMDET_ROOT', REPO_ROOT / 'third_party/mmdetection'))
MMPOSE_ROOT = Path(os.environ.get('FSV_MMPOSE_ROOT', REPO_ROOT / 'third_party/mmpose'))
CHECKPOINT_DIR = Path(os.environ.get('FSV_CHECKPOINT_DIR', REPO_ROOT / 'checkpoints'))

_D2 = 'https://download.openmmlab.com/mmdetection/v2.0'
_D3 = 'https://download.openmmlab.com/mmdetection/v3.0'
_P = 'https://download.openmmlab.com/mmpose/v1'


def _m(task, config, url, framework='mmdet'):
    return dict(task=task, config=config, url=url, framework=framework)


# name -> task, config (relative to the mmdetection / mmpose clone), checkpoint URL.
MODEL_ZOO = {
    # ---- object detection (Tables 1, 2, Appendix J) ----
    'faster_rcnn': _m('det', 'configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py',
                      f'{_D2}/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'),
    'convnext': _m('det', 'configs/convnext/mask-rcnn_convnext-t-p4-w7_fpn_amp-ms-crop-3x_coco.py',
                   f'{_D2}/convnext/mask_rcnn_convnext-t_p4_w7_fpn_fp16_ms-crop_3x_coco/mask_rcnn_convnext-t_p4_w7_fpn_fp16_ms-crop_3x_coco_20220426_154953-050731f4.pth'),
    'fcos': _m('det', 'configs/fcos/fcos_r50-dcn-caffe_fpn_gn-head-center-normbbox-centeronreg-giou_1x_coco.py',
               f'{_D2}/fcos/fcos_center-normbbox-centeronreg-giou_r50_caffe_fpn_gn-head_dcn_1x_coco/fcos_center-normbbox-centeronreg-giou_r50_caffe_fpn_gn-head_dcn_1x_coco-ae4d8b3d.pth'),
    'sparse_rcnn': _m('det', 'configs/sparse_rcnn/sparse-rcnn_r101_fpn_ms-480-800-3x_coco.py',
                      f'{_D2}/sparse_rcnn/sparse_rcnn_r101_fpn_mstrain_480-800_3x_coco/sparse_rcnn_r101_fpn_mstrain_480-800_3x_coco_20201223_121552-6c46c9d6.pth'),
    'yolov3': _m('det', 'configs/yolo/yolov3_d53_8xb8-ms-416-273e_coco.py',
                 f'{_D2}/yolo/yolov3_d53_mstrain-416_273e_coco/yolov3_d53_mstrain-416_273e_coco-2b60fcd9.pth'),
    'yolox': _m('det', 'configs/yolox/yolox_l_8xb8-300e_coco.py',
                f'{_D2}/yolox/yolox_l_8x8_300e_coco/yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth'),
    'detr': _m('det', 'configs/detr/detr_r50_8xb2-150e_coco.py',
               f'{_D3}/detr/detr_r50_8xb2-150e_coco/detr_r50_8xb2-150e_coco_20221023_153551-436d03e8.pth'),
    'dino': _m('det', 'configs/dino/dino-5scale_swin-l_8xb2-12e_coco.py',
               f'{_D3}/dino/dino-5scale_swin-l_8xb2-12e_coco/dino-5scale_swin-l_8xb2-12e_coco_20230228_072924-a654145f.pth'),
    'swin': _m('det', 'configs/swin/mask-rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco.py',
               f'{_D2}/swin/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_131725-bacf6f7b.pth'),
    'vitdet': _m('det', 'projects/ViTDet/configs/vitdet_mask-rcnn_vit-b-mae_lsj-100e.py',
                 f'{_D3}/vitdet/vitdet_mask-rcnn_vit-b-mae_lsj-100e/vitdet_mask-rcnn_vit-b-mae_lsj-100e_20230328_153519-e15fe294.pth'),
    # ---- instance segmentation (Table 3a) ----
    'cascade_mask': _m('inst', 'configs/cascade_rcnn/cascade-mask-rcnn_r50_fpn_1x_coco.py',
                       f'{_D2}/cascade_rcnn/cascade_mask_rcnn_r50_fpn_1x_coco/cascade_mask_rcnn_r50_fpn_1x_coco_20200203-9d4dcb24.pth'),
    'mask2former_inst': _m('inst', 'configs/mask2former/mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco.py',
                           f'{_D3}/mask2former/mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco/mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco_20220508_091649-01b0f990.pth'),
    'queryinst': _m('inst', 'configs/queryinst/queryinst_r50_fpn_1x_coco.py',
                    f'{_D2}/queryinst/queryinst_r50_fpn_1x_coco/queryinst_r50_fpn_1x_coco_20210907_084916-5a8f1998.pth'),
    # ---- panoptic segmentation (Table 3b) ----
    'mask2former_pan': _m('pano', 'configs/mask2former/mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco-panoptic.py',
                          f'{_D3}/mask2former/mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco-panoptic/mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco-panoptic_20220326_224553-3ec9e0ae.pth'),
    'maskformer': _m('pano', 'configs/maskformer/maskformer_r50_ms-16xb1-75e_coco.py',
                     f'{_D3}/maskformer/maskformer_r50_ms-16xb1-75e_coco/maskformer_r50_ms-16xb1-75e_coco_20230116_095226-baacd858.pth'),
    'panoptic_fpn': _m('pano', 'configs/panoptic_fpn/panoptic-fpn_r50_fpn_1x_coco.py',
                       f'{_D2}/panoptic_fpn/panoptic_fpn_r50_fpn_1x_coco/panoptic_fpn_r50_fpn_1x_coco_20210821_101153-9668fd13.pth'),
    # ---- human pose estimation (Table 3c) ----
    'cid': _m('pose', 'configs/body_2d_keypoint/cid/coco/cid_hrnet-w48_8xb20-140e_coco-512x512.py',
              f'{_P}/body_2d_keypoint/cid/coco/cid_hrnet-w48_8xb20-140e_coco-512x512_a36c3ecf-20230207.pth', 'mmpose'),
    'dekr': _m('pose', 'configs/body_2d_keypoint/dekr/coco/dekr_hrnet-w32_8xb10-140e_coco-512x512.py',
               f'{_P}/body_2d_keypoint/dekr/coco/dekr_hrnet-w32_8xb10-140e_coco-512x512_ac7c17bf-20221228.pth', 'mmpose'),
    'hrnet': _m('pose', 'configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py',
                f'{_P}/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192-81c58e40_20220909.pth', 'mmpose'),
    'rtmo': _m('pose', 'configs/body_2d_keypoint/rtmo/coco/rtmo-m_16xb16-600e_coco-640x640.py',
               f'{_P}/projects/rtmo/rtmo-m_16xb16-600e_coco-640x640-6f4e0306_20231211.pth', 'mmpose'),
    'rtmpose': _m('pose', 'configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py',
                  f'{_P}/projects/rtmposev1/rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth', 'mmpose'),
    'vitpose': _m('pose', 'configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192.py',
                  f'{_P}/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth', 'mmpose'),
    'yoloxpose': _m('pose', 'configs/body_2d_keypoint/yoloxpose/coco/yoloxpose_m_8xb32-300e_coco-640.py',
                    f'{_P}/body_2d_keypoint/yolox_pose/yoloxpose_m_8xb32-300e_coco-640-84e9a538_20230829.pth', 'mmpose'),
}
# Mask-free variants of the Mask R-CNN detectors (same checkpoints), used as
# TOG-V surrogates: without ground-truth masks their mask loss cannot be computed.
for _name in ('swin', 'convnext', 'vitdet'):
    MODEL_ZOO[f'{_name}_nomask'] = dict(
        MODEL_ZOO[_name], config=MODEL_ZOO[_name]['config'].replace('.py', '_no_mask.py'))

# Victims of each task, in the column order of the paper's tables.
VICTIMS = {
    'det': ['faster_rcnn', 'convnext', 'fcos', 'sparse_rcnn', 'yolov3', 'yolox', 'detr', 'dino', 'swin', 'vitdet'],
    'inst': ['cascade_mask', 'mask2former_inst', 'queryinst'],
    'pano': ['mask2former_pan', 'maskformer', 'panoptic_fpn'],
    'pose': ['cid', 'dekr', 'hrnet', 'rtmo', 'rtmpose', 'vitpose', 'yoloxpose'],
}
# TOG-V needs the detector's training loss: the mask-free variant for Mask R-CNNs.
TOG_MODEL = {'swin': 'swin_nomask', 'convnext': 'convnext_nomask', 'vitdet': 'vitdet_nomask'}


def checkpoint_path(name):
    return CHECKPOINT_DIR / MODEL_ZOO[name]['url'].rsplit('/', 1)[-1]


def config_path(name):
    root = MMPOSE_ROOT if MODEL_ZOO[name]['framework'] == 'mmpose' else MMDET_ROOT
    return root / MODEL_ZOO[name]['config']


def ensure_projects_importable():
    """ViTDet's config imports `projects.ViTDet.vitdet`, which only exists in
    the mmdetection clone: expose its `projects/` folder as a namespace."""
    if 'projects' not in sys.modules:
        ns = types.ModuleType('projects')
        ns.__path__ = [str(MMDET_ROOT / 'projects')]
        sys.modules['projects'] = ns


def init_pose_model(name, checkpoint=None, device='cuda:0'):
    """MMPose model. Its configs give the dataset metainfo as a path relative to
    the MMPose root (configs/_base_/datasets/...), so build it from there."""
    from mmpose.apis import init_model
    cwd = os.getcwd()
    os.chdir(MMPOSE_ROOT)
    try:
        return init_model(str(config_path(name)), checkpoint, device=device)
    finally:
        os.chdir(cwd)


def load_model(name, device='cuda:0'):
    """COCO-pretrained model in eval mode, parameters frozen."""
    ensure_projects_importable()
    ckpt = checkpoint_path(name)
    if not ckpt.exists():
        raise FileNotFoundError(f'{ckpt} not found. Run `uv run python scripts/download_checkpoints.py`.')
    if MODEL_ZOO[name]['framework'] == 'mmpose':
        model = init_pose_model(name, str(ckpt), device)
    else:
        from mmdet.apis import init_detector
        model = init_detector(str(config_path(name)), str(ckpt), device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def backbone_features(name, model, x):
    """Intermediate features attacked by FS-V: the backbone stages for the
    MMDetection models, `extract_feat` (backbone, and neck if any) for the
    MMPose models, as in the research code."""
    feats = model.extract_feat(x) if MODEL_ZOO[name]['framework'] == 'mmpose' else model.backbone(x)
    return (feats,) if isinstance(feats, torch.Tensor) else feats


# ----------------------------------------------------------------- preprocessing
def _flat3(v):
    v = v.detach().flatten().cpu().tolist() if isinstance(v, torch.Tensor) else [float(x) for x in v]
    return v * 3 if len(v) == 1 else v


def model_preprocessing(model):
    """(mean, std, expects_rgb) as the model's own data_preprocessor applies them."""
    dp = model.data_preprocessor
    enable = getattr(dp, '_enable_normalize', hasattr(dp, 'mean') and hasattr(dp, 'std'))
    if enable and hasattr(dp, 'mean') and hasattr(dp, 'std'):
        mean, std = _flat3(dp.mean), _flat3(dp.std)
    else:
        mean, std = [0.0] * 3, [1.0] * 3
    conv = getattr(dp, '_channel_conversion', None)
    if conv is None:
        conv = getattr(dp, 'channel_conversion', True)
    return mean, std, bool(conv)


def pad_divisor(name, model):
    """Size divisor the FS-V input is zero-padded to (32 when the model sets none)."""
    div = getattr(model.data_preprocessor, 'pad_size_divisor', 32)
    if MODEL_ZOO[name]['framework'] == 'mmpose':
        return 32 if div is None or div <= 1 else div
    return div or 1
