import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from analysis import shard_value
from dataset import read_image_manifest


def load_scores(data, image_count):
    shards = sorted(data.glob('shard_*.npz'))
    if not shards:
        raise ValueError(f'No shard_*.npz in {data}. The image-level data directory is required.')

    seen = np.zeros(image_count, dtype=bool)
    scores = np.full(image_count, np.nan)
    for path in shards:
        with np.load(path) as shard:
            indices = shard['indices']
            steps = shard_value(shard, 'rigid_noise', 'map_patch_step_original')
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= image_count)):
            raise ValueError(f'Invalid manifest indices in {path}')
        if np.unique(indices).size != indices.size or seen[indices].any():
            raise ValueError(f'Duplicate manifest indices in {path}')
        if (steps.ndim != 3 or steps.shape[0] != indices.size
                or steps.shape[1] != steps.shape[2] + 1 or steps.shape[2] < 18):
            raise ValueError(f'Expected image × CLS block × Patch transition array in {path}')

        # Transition 14→15 has zero-based index 13. Average over fixed CLS blocks first.
        window = steps[:, :, 13:18]
        if not np.isfinite(window).all():
            raise ValueError(f'Nonfinite Patch transition distances in {path}')
        distances = np.clip(window, 0, 2).mean(axis=1, dtype=np.float64)
        totals = distances.sum(axis=1)
        scores[indices] = np.divide(distances[:, 0], totals,
                                    out=np.full(indices.size, np.nan), where=totals > 0)
        seen[indices] = True
    if not seen.all():
        raise ValueError(f'Missing scores for {(~seen).sum()} manifest rows in {data}')
    return scores


def main():
    parser = argparse.ArgumentParser(description='Test the original-image 14→15 Patch transition share.')
    parser.add_argument('--run', required=True, type=Path, help='Evolution run directory containing data/')
    args = parser.parse_args()
    data = args.run / 'data'
    try:
        rows = read_image_manifest(data / 'manifest.csv')
        scores = load_scores(data, len(rows))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    output = args.run / 'report' / 'test_score'
    output.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(scores)
    fake = np.array([row['label'] == 'fake' for row in rows])
    generators = np.array([row['generator'] for row in rows])

    with (output / 'scores.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['index', 'path', 'generator', 'label', 'score'])
        for index, (row, score) in enumerate(zip(rows, scores)):
            writer.writerow([index, row['path'], row['generator'], row['label'],
                             score if valid[index] else ''])

    aurocs = []
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['generator', 'n_real_scored', 'n_fake_scored', 'n_unscored', 'auroc'])
        for generator in sorted(set(generators)):
            group = (generators == generator)
            mask = group & valid
            n_real = np.count_nonzero(mask & ~fake)
            n_fake = np.count_nonzero(mask & fake)
            auc = roc_auc_score(fake[mask], scores[mask]) if n_real and n_fake else None
            if auc is not None:
                aurocs.append(auc)
            writer.writerow([generator, n_real, n_fake, np.count_nonzero(group & ~valid), auc])
        macro = np.mean(aurocs) if len(aurocs) == len(set(generators)) else None
        writer.writerow(['macro', np.count_nonzero(valid & ~fake), np.count_nonzero(valid & fake),
                         np.count_nonzero(~valid), macro])

    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 41)
    for label, title in ((False, 'Real'), (True, 'Fake')):
        group_scores = scores[valid & (fake == label)]
        if group_scores.size:
            counts, _ = np.histogram(group_scores, bins=bins)
            ax.stairs(counts / group_scores.size, bins, label=title, linewidth=2)
    ax.set(xlabel='14→15 share of the 14→19 change', ylabel='Fraction of images per bin', xlim=(0, 1))
    if valid.any():
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'distribution.png', dpi=160)
    plt.close(fig)

    if macro is not None:
        print(f'Macro AUROC (fake higher): {macro:.4f}')
    else:
        print('Macro AUROC unavailable: a generator has no scored images in one class.')
    print(f'Scored {valid.sum()}/{len(rows)} images. Saved to {output}')


if __name__ == '__main__':
    main()
