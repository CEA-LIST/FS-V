"""Generate FS-V or TOG-V adversarial images for a folder of images.

    uv run python scripts/run_attack.py --method fsv --surrogate detr \
        --images data/coco/val2017 --out_dir results/fsv_detr

Writes <out_dir>/advs/<image id>.png and <out_dir>/run.json. Images already
in advs/ are skipped, so an interrupted run can be resumed. Split a run over
several jobs with --shard i/n (same --out_dir).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fsv.attacks import (FeatureSurrogate, FSVConfig, LossSurrogate, TOGConfig,  # noqa: E402
                         fsv_attack, tog_attack)
from fsv.data import list_images, seed_everything, shard  # noqa: E402
from fsv.models import MODEL_ZOO, TOG_MODEL, VICTIMS  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', choices=['fsv', 'togv'], default='fsv')
    p.add_argument('--surrogate', nargs='+', required=True, choices=list(MODEL_ZOO),
                   help='surrogate model(s); several = ensemble (FS-V only)')
    p.add_argument('--images', required=True, help='folder of clean images')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--shard', help='i/n: process part i (0-based) of n of the sorted images')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eps', type=float, default=16)
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--alpha', type=float, help='step size (FS-V: 1, TOG-V: 3 * eps / iters)')
    p.add_argument('--momentum', type=float, default=1.0)
    p.add_argument('--n_views', type=int, default=3, help='TOG-V: image + n_views-1 input-diversity views')
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out_dir)
    (out / 'advs').mkdir(parents=True, exist_ok=True)
    (out / ('run.json' if not args.shard else f'run_{args.shard.replace("/", "of")}.json')).write_text(
        json.dumps(vars(args), indent=2))

    if args.method == 'fsv':
        cfg = FSVConfig(eps=args.eps, iters=args.iters, momentum=args.momentum,
                        alpha=1.0 if args.alpha is None else args.alpha)
        surrogates = [FeatureSurrogate(n, args.device) for n in args.surrogate]
        attack = lambda im: fsv_attack(im, surrogates, cfg)  # noqa: E731
    else:
        assert len(args.surrogate) == 1, 'TOG-V uses a single surrogate'
        name = TOG_MODEL.get(args.surrogate[0], args.surrogate[0])
        assert name in VICTIMS['det'] or name in TOG_MODEL.values(), 'TOG-V needs an object detector'
        cfg = TOGConfig(eps=args.eps, iters=args.iters, momentum=args.momentum, n_views=args.n_views)
        if args.alpha is not None:
            cfg.alpha_mult = args.alpha * args.iters / args.eps
        surrogate = LossSurrogate(name, args.device)
        attack = lambda im: tog_attack(im, surrogate, cfg)  # noqa: E731
    print(f'{args.method} surrogates={args.surrogate} {cfg}')

    images = list_images(args.images)
    ids = shard(list(images), args.shard)
    for image_id in tqdm(ids):
        dst = out / 'advs' / f'{image_id}.png'
        if dst.exists():
            continue
        im = np.array(Image.open(images[image_id]).convert('RGB'))
        seed_everything(image_id, args.seed)
        adv = attack(im)
        tmp = dst.parent / f'.{image_id}.part'  # written then renamed: no half-written png
        Image.fromarray(adv).save(tmp, format='PNG')
        tmp.rename(dst)


if __name__ == '__main__':
    main()
