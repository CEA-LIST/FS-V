"""FS-V (ours) and the TOG-V baseline.

Both are L_inf MI-FGSM attacks on a single image in [0, 255] RGB.

FS-V   pushes the intermediate backbone features of the surrogate(s) to zero:
       loss = -sum_stages MSE(f, 0), averaged over 3 stochastic views per step.
TOG-V  minimises the surrogate detector's training loss with an empty target
       (no object), i.e. it trains the detector to see nothing, averaged over the
       image and 2 input-diversity views (random shrink + zero padding) per step.
"""
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .models import backbone_features, load_model, model_preprocessing, pad_divisor
from .transforms import fsv_views, pad_to_min_size


# ======================================================================= FS-V
@dataclass
class FSVConfig:
    eps: float = 16.0        # L_inf budget (pixel scale)
    iters: int = 50          # K
    alpha: float = 1.0       # step size
    momentum: float = 1.0    # mu
    prob: float = 1.0        # probability of each input transformation
    min_size: int = 640      # images are zero-padded to at least min_size x min_size
    fp16: bool = True        # forward passes under CUDA autocast


class FeatureSurrogate:
    """A model whose backbone features FS-V suppresses."""

    def __init__(self, name, device='cuda:0'):
        self.name, self.device = name, device
        self.model = load_model(name, device)
        mean, std, self.rgb = model_preprocessing(self.model)
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.div = pad_divisor(name, self.model)

    def features(self, x):
        """x: (B,3,H,W) RGB in [0,255] -> tuple of feature maps."""
        x = x.clamp(0, 255)
        if not self.rgb:
            x = x[:, [2, 1, 0]]
        x = (x - self.mean) / self.std
        h, w = x.shape[-2:]
        ph, pw = -h % self.div, -w % self.div
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), 'constant', 0)
        return backbone_features(self.name, self.model, x)


def fsv_attack(im, surrogates, cfg=FSVConfig()):
    """im: HxWx3 uint8 RGB. Returns the adversarial image (HxWx3 uint8)."""
    device = surrogates[0].device
    h, w = im.shape[:2]
    x0 = torch.from_numpy(pad_to_min_size(im, cfg.min_size)).permute(2, 0, 1)[None].float().to(device)
    noise = torch.randint_like(x0, low=-2, high=3).float().requires_grad_(True)
    grad = torch.zeros_like(x0)

    for _ in range(cfg.iters):
        views = fsv_views(x0 + noise, cfg.prob)
        loss = torch.tensor(0.0, device=device)
        with torch.amp.autocast(device_type='cuda', enabled=cfg.fp16):
            for s in surrogates:
                model_loss = torch.tensor(0.0, device=device)
                for f in s.features(views):
                    model_loss = model_loss - F.mse_loss(f, torch.zeros_like(f))
                loss = loss + model_loss / len(surrogates)
        loss.backward()
        with torch.no_grad():
            g = noise.grad
            grad.mul_(cfg.momentum).add_(g / (g.abs().mean(dim=[1, 2, 3], keepdim=True) + 1e-12))
            noise.add_(cfg.alpha * grad.sign())
            noise.clamp_(-cfg.eps, cfg.eps)
            noise.grad.zero_()

    adv = (x0 + noise).clamp(0, 255)
    return adv[0].detach().cpu().numpy().transpose(1, 2, 0).astype(np.uint8)[:h, :w]


# ====================================================================== TOG-V
@dataclass
class TOGConfig:
    eps: float = 16.0
    iters: int = 50
    alpha_mult: float = 3.0   # alpha = alpha_mult * eps / iters (0.96)
    momentum: float = 1.0
    n_views: int = 3          # the image + (n_views - 1) input-diversity views per step (Table 1: 3)

    @property
    def alpha(self):
        return self.alpha_mult * self.eps / self.iters


def _sum_losses(loss_dict):
    """Sum of every loss term (lists are per-level terms); accuracies are left out."""
    total = 0.
    for key, value in loss_dict.items():
        if 'loss' in key:
            total = total + (sum(value) if isinstance(value, (list, tuple)) else value)
    return total


class LossSurrogate:
    """A detector whose training loss TOG-V minimises. The test-time resize,
    normalisation and padding are replicated with differentiable ops."""

    def __init__(self, name, device='cuda:0'):
        self.name, self.device = name, device
        self.model = load_model(name, device)
        mean, std, self.rgb = model_preprocessing(self.model)
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.resize = next(t for t in self.model.cfg.test_dataloader.dataset.pipeline if t['type'] == 'Resize')
        dp = self.model.data_preprocessor
        self.div = getattr(dp, 'pad_size_divisor', 1) or 1
        pad = getattr(dp, 'pad_value', 0)
        self.pad_value = float(pad.flatten()[0]) if isinstance(pad, (torch.Tensor, np.ndarray)) else float(pad)

    def _meta(self, h, w):
        s = 1.0
        if self.resize.get('keep_ratio', False):
            s = min(self.resize['scale'][1] / h, self.resize['scale'][0] / w)
        hr, wr = int(h * s), int(w * s)
        hp, wp = (hr + self.div - 1) // self.div * self.div, (wr + self.div - 1) // self.div * self.div
        return dict(img_shape=(hr, wr), pad_shape=(hp, wp, 3),
                    scale_factor=np.array([s] * 4, dtype=np.float32))

    def vanishing_loss(self, x0, pert):
        """Training loss on x0 + pert with no ground-truth object."""
        from mmdet.structures import DetDataSample
        from mmengine.structures import InstanceData

        is_dino = self.name == 'dino'
        if is_dino:  # DINO builds its denoising queries only in train mode
            self.model.train()
            for m in self.model.modules():
                if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
                    m.eval()
        meta = self._meta(*x0.shape[-2:])
        x = (x0 + pert).clamp(0, 255)
        if not self.rgb:
            x = x[:, [2, 1, 0]]
        x = F.interpolate(x, size=meta['img_shape'], mode='bilinear', align_corners=True)
        x = (x - self.mean) / self.std
        (hr, wr), (hp, wp) = meta['img_shape'], meta['pad_shape'][:2]
        x = F.pad(x, (0, wp - wr, 0, hp - hr), 'constant', self.pad_value)

        sample = DetDataSample()
        sample.gt_instances = InstanceData(bboxes=torch.zeros((0, 4), device=self.device),
                                           labels=torch.zeros((0,), dtype=torch.long, device=self.device))
        sample.set_metainfo(meta)
        sample.batch_input_shape = tuple(x.shape[-2:])
        loss = _sum_losses(self.model.loss(x, [sample]))
        if is_dino:
            self.model.eval()
        return loss


def input_diversity(x, s_min=0.85, s_max=1.0):
    """Shrink by a factor in [s_min, s_max] and zero-pad back to the original size at a random position."""
    h, w = x.shape[-2:]
    s = random.uniform(s_min, s_max)
    nh, nw = int(h * s), int(w * s)
    x = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False)
    left = random.randint(0, w - nw) if w > nw else 0
    top = random.randint(0, h - nh) if h > nh else 0
    return F.pad(x, (left, w - nw - left, top, h - nh - top), mode='constant', value=0.)


def tog_attack(im, surrogate, cfg=TOGConfig()):
    """im: HxWx3 uint8 RGB. Returns the adversarial image (HxWx3 uint8)."""
    x0 = torch.from_numpy(im).permute(2, 0, 1)[None].float().to(surrogate.device)
    pert = torch.zeros_like(x0)
    grad = torch.zeros_like(x0)
    for _ in range(cfg.iters):
        pert.requires_grad_(True)
        (surrogate.vanishing_loss(x0, pert) / cfg.n_views).backward()
        for _ in range(cfg.n_views - 1):
            random.random()  # the research code drew a (always passed) probability check here
            adv_view = input_diversity((x0 + pert).clamp(0, 255))
            (surrogate.vanishing_loss(x0, adv_view - x0) / cfg.n_views).backward()
        with torch.no_grad():
            g = pert.grad.clone()
            if cfg.momentum > 0:
                scale = g.abs().mean(dim=[1, 2, 3], keepdim=True)
                g = torch.where(scale > 0, g / scale, g)
                grad = cfg.momentum * grad + g
                g = grad
            pert = (pert - cfg.alpha * g.sign()).clamp(-cfg.eps, cfg.eps)
    adv = (x0 + pert).clamp(0, 255)
    return adv[0].cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
