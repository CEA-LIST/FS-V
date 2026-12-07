"""Input transformations of FS-V (Sec. 3 of the paper): random-axis rotation,
adaptive random resizing with padding, horizontal flip."""
import random

import numpy as np
import torch.nn.functional as F
from torchvision.transforms.functional import rotate


def random_axis_rotation(x, theta=10.0):
    """Rotate by an angle in [-theta, theta] degrees around a random point
    (nearest-neighbour, zero fill)."""
    h, w = x.shape[-2:]
    cx, cy = random.uniform(0, w), random.uniform(0, h)
    angle = random.random() * 2 * theta - theta
    return rotate(x, angle, center=[int(cx), int(cy)])


def adaptive_random_resizing(x, s_min=0.85, s_max=0.98):
    """Shrink by a factor in [s_min, s_max] and zero-pad back to the original
    size at a random position."""
    h, w = x.shape[-2:]
    s = random.uniform(s_min, s_max)
    nh, nw = int(h * s), int(w * s)
    x = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=True)
    left, top = random.randint(0, w - nw), random.randint(0, h - nh)
    return F.pad(x, (left, w - nw - left, top, h - nh - top), mode='constant', value=0.)


def horizontal_flip(x):
    return x.flip(-1)


def fsv_views(x, prob=1.0):
    """The three views of one FS-V iteration, stacked as a batch: rotated,
    then also resized, then also flipped (flip with probability 0.5). Each
    transformation is applied with probability `prob` (1 in the paper)."""
    import torch
    views = []
    if random.random() < prob:
        x = random_axis_rotation(x)
    views.append(x)
    if random.random() < prob:
        x = adaptive_random_resizing(x)
    views.append(x)
    if random.random() < prob and random.random() < 0.5:
        x = horizontal_flip(x)
    views.append(x)
    return torch.cat(views, 0)


def pad_to_min_size(im, size=640):
    """Zero-pad an HxWx3 image at the bottom/right to at least size x size."""
    h, w = im.shape[:2]
    return np.pad(im, ((0, max(0, size - h)), (0, max(0, size - w)), (0, 0)))
