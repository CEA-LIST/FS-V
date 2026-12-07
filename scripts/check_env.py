"""Check the environment before a long run: every model builds (on CPU, without
its weights) and every checkpoint is present.

    uv run python scripts/check_env.py              # every model of the paper
    uv run python scripts/check_env.py detr dekr    # some models only
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from fsv.models import MODEL_ZOO, checkpoint_path, config_path  # noqa: E402

BUILD = '''
import sys; sys.path.insert(0, {repo!r})
from fsv.models import MODEL_ZOO, config_path, ensure_projects_importable, init_pose_model
ensure_projects_importable()
name = {name!r}
if MODEL_ZOO[name]['framework'] == 'mmpose':
    init_pose_model(name, None, device='cpu')
else:
    from mmdet.apis import init_detector
    init_detector(str(config_path(name)), None, device='cpu')
'''


def main():
    import torch
    names = sys.argv[1:] or list(MODEL_ZOO)
    print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
    failed = []
    for name in names:
        problems = []
        if not config_path(name).exists():
            problems.append(f'config missing: {config_path(name)}')
        if not checkpoint_path(name).exists():
            problems.append(f'checkpoint missing: {checkpoint_path(name)}')
        if config_path(name).exists():  # one process per model: OpenMMLab registries are global
            r = subprocess.run([sys.executable, '-c', BUILD.format(repo=str(REPO), name=name)],
                               capture_output=True, text=True)
            if r.returncode:
                problems.append('cannot build: ' + (r.stderr.strip().splitlines() or ['?'])[-1])
        print(f'[{"ok" if not problems else "FAIL"}] {name}' + ''.join(f'\n       {p}' for p in problems),
              flush=True)
        if problems:
            failed.append(name)
    if failed:
        sys.exit(f'\n{len(failed)} model(s) not usable: {", ".join(failed)}')
    print(f'\nall {len(names)} models OK')


if __name__ == '__main__':
    assert all(n in MODEL_ZOO for n in sys.argv[1:]), f'unknown model; choose from {list(MODEL_ZOO)}'
    main()
