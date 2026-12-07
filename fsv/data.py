"""Image listing, sharding, seeding and annotation files matching a folder of images."""
import json
import random
import zlib
from pathlib import Path

import numpy as np
import torch

IMG_EXTS = ('.jpg', '.jpeg', '.png')


def list_images(folder):
    """{file stem: path} of the images of a folder, sorted by name."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)
    return {p.stem: p for p in files}


def shard(items, spec):
    """Keep part i of n ('i/n', 0-based) of a list, by contiguous blocks."""
    if not spec:
        return items
    i, n = (int(v) for v in spec.split('/'))
    assert 0 <= i < n, f'bad shard {spec}'
    size = -(-len(items) // n)
    return items[i * size:(i + 1) * size]


def seed_everything(image_id, seed):
    """Per-image seed: an image gets the same random draws whatever the shard."""
    s = (zlib.crc32(str(image_id).encode()) + seed) % 2**32
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def annotations_for(ann_file, images, out_file, subset=False):
    """Copy of a COCO annotation file whose image `file_name`s point to the
    files of `images` (e.g. .png adversarial images instead of the .jpg
    originals). Images missing from the folder are an error, unless `subset`:
    then only the images of the folder are kept (quick tests)."""
    with open(ann_file) as f:
        ann = json.load(f)
    files = list_images(images)
    missing = [im['file_name'] for im in ann['images'] if Path(im['file_name']).stem not in files]
    if missing and not subset:
        raise FileNotFoundError(f'{len(missing)} images of {ann_file} are missing from {images}, '
                                f'e.g. {missing[:3]} (use --subset to evaluate on the images present)')
    if missing:
        keep = {im['id'] for im in ann['images'] if Path(im['file_name']).stem in files}
        ann['images'] = [im for im in ann['images'] if im['id'] in keep]
        ann['annotations'] = [a for a in ann['annotations'] if a['image_id'] in keep]
    for im in ann['images']:
        im['file_name'] = files[Path(im['file_name']).stem].name
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, 'w') as f:
        json.dump(ann, f)
    return str(out_file)
