#!/usr/bin/env bash
# Clone MMDetection v3.2.0 and MMPose v1.3.2 into third_party/ and add the few
# files FS-V needs:
#   - a pyproject.toml in each, so that uv installs them as workspace members (editable),
#   - mask-free configs of the Mask R-CNN detectors (TOG-V surrogates).
# The OpenMMLab code itself is not modified.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
det=third_party/mmdetection
pose=third_party/mmpose
[ -d $det ] || git clone --branch v3.2.0 --depth 1 https://github.com/open-mmlab/mmdetection.git $det
[ -d $pose ] || git clone --branch v1.3.2 --depth 1 https://github.com/open-mmlab/mmpose.git $pose
cp openmmlab_overlay/mmdetection/pyproject.toml $det/pyproject.toml
cp openmmlab_overlay/mmpose/pyproject.toml $pose/pyproject.toml
cp openmmlab_overlay/mmdetection/configs/swin/*_no_mask.py $det/configs/swin/
cp openmmlab_overlay/mmdetection/configs/convnext/*_no_mask.py $det/configs/convnext/
cp openmmlab_overlay/mmdetection/projects/ViTDet/configs/*_no_mask.py $det/projects/ViTDet/configs/
echo "MMDetection v3.2.0 and MMPose v1.3.2 ready in third_party/"
