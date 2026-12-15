"""Regenerate the descriptive literature comparison. Never pool different protocols."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SCENES = "bicycle bonsai counter flowers garden kitchen room stump treehill".split()
# AUSE and Pearson from QuantileGS Tables 1 and 5, in that order.
REFERENCE = {
    "mean": ((.315, .371), (.316, .368)),
    "bonsai": ((.299, .340), (.300, .343)),
    "stump": ((.306, .481), (.309, .450)),
}

def compute():
    with (ROOT / 'data/profile_folds.csv').open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for scene in SCENES:
        groups = []
        splits = []
        for method, width in [('sh4', 13), ('error_only', 21)]:
            group = [r for r in rows if r['scene'] == scene and r['method'] == method]
            if sorted(int(r['fold']) for r in group) != list(range(4)) or any(int(r['maps']) != width for r in group):
                raise ValueError((scene, method))
            splits.append(sorted((r['fold'], r['calibration'], r['cameras']) for r in group))
            groups.append(tuple(mean(float(r[k]) for r in group) for k in ('ause','pearson')))
        if splits[0] != splits[1]:
            raise ValueError(f'Unpaired calibration folds for {scene}')
        out[scene] = groups
    out['mean'] = [tuple(mean(out[s][i][j] for s in SCENES) for j in range(2)) for i in range(2)]
    return out

if __name__ == '__main__':
    scores = compute()
    print('Descriptive only. Each cell gives AUSE / Pearson.')
    print('| Mip-NeRF 360 | PRIMU* rerun | Next 21 | QuantileGS-U | QuantileGS-C |')
    print('|---|---|---|---|---|')
    for key, refs in REFERENCE.items():
        cells = [f'{a:.4f} / {p:.4f}' for a,p in scores[key]] + [f'{a:.3f} / {p:.3f}' for a,p in refs]
        print('| ' + ' | '.join([key, *cells]) + ' |')
