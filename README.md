# FS-V: Feature Suppression for Vanishing

Code of *Feature Suppression for Black-Box Vanishing Adversarial Attack in Object Detection*
(A. Winter, R. Audigier, A. Loesch, B. Luvison, CEA-List), ACCV 2026.

FS-V is a black-box vanishing attack: it makes the detections of unseen models disappear. Instead of a detection
loss, it pushes the backbone activations of a surrogate model to zero (MI-FGSM, averaged over rotated, resized and
flipped views of the image). Because it never uses the task head, the same attack also works on instance
segmentation, panoptic segmentation and pose estimation models.

## Install

Linux, NVIDIA GPU (CUDA 12.1), [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/CEA-LIST/FS-V.git && cd FS-V
bash scripts/setup_openmmlab.sh                   # MMDetection 3.2.0 and MMPose 1.3.2 into third_party/
uv sync
uv run python scripts/download_checkpoints.py     # 23 COCO-pretrained models
```

## Data

[MS COCO 2017 val](https://cocodataset.org/#download) in `data/coco`:

```
data/coco/val2017/
data/coco/annotations/instances_val2017.json
data/coco/annotations/person_keypoints_val2017.json
data/coco/annotations/panoptic_val2017.json
data/coco/annotations/panoptic_val2017/          # PNGs of panoptic_annotations_trainval2017.zip
```

## Attack

```bash
uv run python scripts/run_attack.py --method fsv --surrogate detr \
    --images data/coco/val2017 --out_dir results/fsv_detr
```

Writes `results/fsv_detr/advs/*.png`. Defaults are the paper setting: ε = 16, 50 iterations, α = 1, μ = 1.
`--method togv` runs the TOG-V baseline (detection surrogates only; α = 3ε/50, the image plus 2 input-diversity
views per step, `--n_views`). Split a run over several GPUs with `--shard i/n` (same `--out_dir`); an interrupted
run resumes where it stopped.

Options: `--eps`, `--iters`, `--alpha`, `--momentum`, `--seed`; several `--surrogate` names attack an ensemble (FS-V).

Surrogates: `faster_rcnn convnext fcos sparse_rcnn yolov3 yolox detr dino swin vitdet` (detection),
`cascade_mask mask2former_inst queryinst`, `mask2former_pan maskformer panoptic_fpn`,
`cid dekr hrnet rtmo rtmpose vitpose yoloxpose`.

## Evaluation

```bash
uv run python scripts/evaluate.py --task det --images results/fsv_detr/advs
uv run python scripts/evaluate.py --task det --images data/coco/val2017 --out results/clean/eval
```

| task | victims | metric |
|---|---|---|
| `det` | the 10 detectors above | mAR@1000; empty-image rate and detections per image at score ≥ 0.3 |
| `inst` | Cascade Mask R-CNN, Mask2Former, QueryInst | mask mAP and mask mAR@1000 |
| `pano` | Mask2Former, MaskFormer, Panoptic FPN | RQ |
| `pose` | CID, DEKR, HRNet, RTMO, RTMPose, ViTPose, YOLOX-Pose | keypoint AR (top-down models on ground-truth boxes) |

`--subset` evaluates on the images present in the folder only, for quick tests.

## Citation

```bibtex
@misc{winter2026featuresuppressionblackboxvanishing,
      title={Feature Suppression for Black-Box Vanishing Adversarial Attack in Object Detection}, 
      author={Alexis Winter and Romaric Audigier and Angélique Loesch and Bertrand Luvison},
      year={2026},
      eprint={2612.02148},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
}
```

## License

[CeCILL v2.1](LICENSE.txt). Built on [MMDetection](https://github.com/open-mmlab/mmdetection) and
[MMPose](https://github.com/open-mmlab/mmpose) (Apache 2.0).
