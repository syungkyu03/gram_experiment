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


SCORE_TITLES = {
    'patch_transition_share': 'Fixed CLS | 14→15 share of 14→19',
    'cls_early_share': 'Fixed Patch | 1→10 share of all transitions',
    'patch_gram_anchor_distance_gain': 'Patch Gram | 23→24 distance gain from block 5',
    'block_cls_gram_anchor_distance_gain': 'Block CLS Gram | 23→24 distance gain from block 5',
}


def share(part, total):
    return np.divide(part, total, out=np.full(part.shape, np.nan), where=total > 0)


def load_scores(data, image_count):
    shards = sorted(data.glob('shard_*.npz'))
    if not shards:
        raise ValueError(f'No shard_*.npz in {data}. The image-level data directory is required.')

    seen = np.zeros(image_count, dtype=bool)
    scores = {name: np.full(image_count, np.nan) for name in SCORE_TITLES}
    for path in shards:
        with np.load(path) as shard:
            indices = shard['indices']
            patch_steps = shard_value(shard, 'rigid_noise', 'map_patch_step_original')
            cls_steps = shard_value(shard, 'rigid_noise', 'map_cls_step_original')
            patch_gram = shard_value(shard, 'rigid_noise', 'depth_original')
            block_cls_gram = shard_value(shard, 'rigid_noise', 'block_original')
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= image_count)):
            raise ValueError(f'Invalid manifest indices in {path}')
        if np.unique(indices).size != indices.size or seen[indices].any():
            raise ValueError(f'Duplicate manifest indices in {path}')
        if patch_gram.ndim != 3 or patch_gram.shape[1] < 24:
            raise ValueError(f'Expected Patch Gram depth matrices with at least 24 blocks in {path}')
        blocks = patch_gram.shape[1]
        if (patch_gram.shape != (indices.size, blocks, blocks)
                or patch_steps.shape != (indices.size, blocks, blocks - 1)
                or cls_steps.shape != (indices.size, blocks - 1, blocks)
                or block_cls_gram.shape != (indices.size, blocks * (blocks - 1) // 2)):
            raise ValueError(f'Inconsistent Evolution array shapes in {path}')

        # Transition 14→15 has zero-based index 13. Average over fixed CLS blocks first.
        patch_window = patch_steps[:, :, 13:18]
        patch_distances = np.clip(patch_window, 0, 2).mean(axis=1, dtype=np.float64)
        cls_distances = np.clip(cls_steps, 0, 2).mean(axis=2, dtype=np.float64)
        patch_anchors = patch_gram[:, 4, [22, 23]]
        # The CLS Gram stores the strict upper triangle in row-major order.
        row, col = np.triu_indices(blocks, k=1)
        cls_anchors = block_cls_gram[:, (row == 4) & ((col == 22) | (col == 23))]
        if not all(np.isfinite(values).all() for values in
                   (patch_window, cls_steps, patch_anchors, cls_anchors)):
            raise ValueError(f'Nonfinite Evolution values in {path}')

        scores['patch_transition_share'][indices] = share(patch_distances[:, 0], patch_distances.sum(axis=1))
        scores['cls_early_share'][indices] = share(cls_distances[:, :9].sum(axis=1), cls_distances.sum(axis=1))
        scores['patch_gram_anchor_distance_gain'][indices] = patch_anchors[:, 0] - patch_anchors[:, 1]
        scores['block_cls_gram_anchor_distance_gain'][indices] = cls_anchors[:, 0] - cls_anchors[:, 1]
        seen[indices] = True
    if not seen.all():
        raise ValueError(f'Missing scores for {(~seen).sum()} manifest rows in {data}')
    return scores


def main():
    parser = argparse.ArgumentParser(description='Evaluate four Evolution scores on stored original-image arrays.')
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
    fake = np.array([row['label'] == 'fake' for row in rows])
    generators = np.array([row['generator'] for row in rows])
    groups = {generator: (generators == generator) for generator in sorted(set(generators))}

    with (output / 'scores.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['index', 'path', 'generator', 'label', *scores])
        for index, (row, values) in enumerate(zip(rows, zip(*scores.values()))):
            writer.writerow([index, row['path'], row['generator'], row['label'],
                             *(value if np.isfinite(value) else '' for value in values)])

    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['score', 'generator', 'n_real_scored', 'n_fake_scored', 'n_unscored', 'auroc'])
        for name, values in scores.items():
            valid = np.isfinite(values)
            aurocs = []
            for generator, group in groups.items():
                mask = group & valid
                n_real = np.count_nonzero(mask & ~fake)
                n_fake = np.count_nonzero(mask & fake)
                auc = roc_auc_score(fake[mask], values[mask]) if n_real and n_fake else None
                if auc is not None:
                    aurocs.append(auc)
                writer.writerow([name, generator, n_real, n_fake, np.count_nonzero(group & ~valid), auc])
            macro = np.mean(aurocs) if len(aurocs) == len(groups) else None
            writer.writerow([name, 'macro', np.count_nonzero(valid & ~fake), np.count_nonzero(valid & fake),
                             np.count_nonzero(~valid), macro])
            result = f'{macro:.4f}' if macro is not None else 'unavailable'
            print(f'{name}: macro AUROC (fake higher) {result} | scored {valid.sum()}/{len(rows)}')

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (name, values) in zip(axes.flat, scores.items()):
        valid = np.isfinite(values)
        score_range = (0, 1) if name.endswith('_share') else None
        bins = np.histogram_bin_edges(values[valid], bins=40, range=score_range)
        for label, title in ((False, 'Real'), (True, 'Fake')):
            group_scores = values[valid & (fake == label)]
            if group_scores.size:
                counts, _ = np.histogram(group_scores, bins=bins)
                ax.stairs(counts / group_scores.size, bins, label=title, linewidth=2)
        ax.set(title=SCORE_TITLES[name], xlabel='Score', ylabel='Fraction of images per bin')
        if valid.any():
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'distribution.png', dpi=160)
    plt.close(fig)

    print(f'Saved to {output}')


if __name__ == '__main__':
    main()
