"""CPU tests of the parts that do not need OpenMMLab models: uv run pytest"""
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fsv.attacks import _sum_losses  # noqa: E402
from fsv.data import annotations_for, shard  # noqa: E402
from fsv.models import model_preprocessing  # noqa: E402
from fsv.transforms import adaptive_random_resizing, fsv_views, pad_to_min_size  # noqa: E402


def test_views_shape_and_padding():
    random.seed(0)
    x = torch.rand(1, 3, 64, 80) * 255
    v = fsv_views(x)
    assert v.shape == (3, 3, 64, 80)
    r = adaptive_random_resizing(torch.ones(1, 3, 100, 100))
    assert r.shape == (1, 3, 100, 100) and r.sum() < 100 * 100 * 3  # shrunk, zero-padded


def test_pad_to_min_size():
    im = np.ones((480, 700, 3), np.uint8)
    p = pad_to_min_size(im)
    assert p.shape == (640, 700, 3) and p[480:].sum() == 0


def test_shard_covers_everything_once():
    items = list(range(5000))
    parts = [shard(items, f'{i}/7') for i in range(7)]
    assert sum(parts, []) == items


def test_annotations_for(tmp_path):
    (tmp_path / 'imgs').mkdir()
    (tmp_path / 'imgs' / '000000000139.png').write_bytes(b'')
    ann = dict(images=[dict(id=139, file_name='000000000139.jpg')], annotations=[], categories=[])
    src = tmp_path / 'a.json'
    src.write_text(json.dumps(ann))
    out = annotations_for(src, tmp_path / 'imgs', tmp_path / 'b.json')
    assert json.loads(Path(out).read_text())['images'][0]['file_name'] == '000000000139.png'


def _fake_model(mean=None, std=None, conv=True):
    dp = types.SimpleNamespace(_channel_conversion=conv, _enable_normalize=mean is not None)
    if mean is not None:
        dp.mean, dp.std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    return types.SimpleNamespace(data_preprocessor=dp)


def test_model_preprocessing():
    # YOLOX-like: BGR input, no normalisation
    assert model_preprocessing(_fake_model(conv=False)) == ([0.0] * 3, [1.0] * 3, False)
    # Faster R-CNN-like: RGB, ImageNet normalisation
    mean, std, rgb = model_preprocessing(_fake_model([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]))
    assert rgb and np.allclose(mean, [123.675, 116.28, 103.53]) and np.allclose(std, [58.395, 57.12, 57.375])


def test_sum_losses_skips_accuracies():
    d = {'loss_cls': torch.tensor(1.), 'loss_rpn': [torch.tensor(2.), torch.tensor(3.)], 'acc': torch.tensor(50.)}
    assert float(_sum_losses(d)) == 6.0
