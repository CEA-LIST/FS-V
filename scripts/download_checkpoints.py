"""Download the COCO-pretrained OpenMMLab checkpoints into checkpoints/.

    uv run python scripts/download_checkpoints.py            # every model of the paper (~5 GB)
    uv run python scripts/download_checkpoints.py detr dekr  # some models only
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fsv.models import MODEL_ZOO, checkpoint_path  # noqa: E402


def main():
    names = sys.argv[1:] or [n for n in MODEL_ZOO if not n.endswith('_nomask')]
    for name in names:
        dst = checkpoint_path(name)
        if dst.exists():
            print(f'[ok]   {name}: {dst.name}')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = MODEL_ZOO[name]['url']
        print(f'[get]  {name}: {url}')
        tmp = dst.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)


if __name__ == '__main__':
    assert all(n in MODEL_ZOO for n in sys.argv[1:]), f'unknown model; choose from {list(MODEL_ZOO)}'
    main()
