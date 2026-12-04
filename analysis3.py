import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from analysis import shard_value
from analysis2 import BLOCKS, EARLY_ANCHORS, csv_value, mean_or_missing, write_scores
from dataset import read_image_manifest


RANKS = (2, 4, 8)
BASELINE = ('rigid_style', 'gaussian_final_cls')
LOWER_IS_FAKE = {'final_step_distance', 'cosine_return', 'projection_return', 'normalized_return'}


def early_projections(similarity):
    """Compute squared projection lengths from a kernel of unit Patch Gram vectors."""
    early_kernel = similarity[:, :EARLY_ANCHORS, :EARLY_ANCHORS].astype(np.float64)
    early_kernel = (early_kernel + early_kernel.swapaxes(1, 2)) / 2
    cross = similarity[:, :EARLY_ANCHORS, EARLY_ANCHORS:].astype(np.float64)
    mean_norm_squared = early_kernel.mean(axis=(1, 2), keepdims=False)[:, None]
    mean_projection = np.divide(cross.mean(axis=1) ** 2, mean_norm_squared,
                                out=np.full_like(cross[:, 0], np.nan), where=mean_norm_squared > 0)

    eigenvalues, eigenvectors = np.linalg.eigh(early_kernel)
    eigenvalues = eigenvalues[:, ::-1]
    eigenvectors = eigenvectors[:, :, ::-1]
    # The kernels were stored from single-precision dot products.
    cutoff = EARLY_ANCHORS * np.finfo(np.float32).eps * eigenvalues[:, :1]
    supported = eigenvalues > np.maximum(cutoff, 0)
    coordinates = eigenvectors.swapaxes(1, 2) @ cross
    energy = np.divide(coordinates ** 2, eigenvalues[:, :, None], out=np.zeros_like(coordinates),
                       where=supported[:, :, None])
    projected = np.cumsum(energy, axis=1)
    curves = {'early_mean': mean_projection}
    curves.update({f'rank_{rank}': projected[:, rank - 1] for rank in RANKS})
    exceeded_unit_norm = {basis: np.count_nonzero(np.any(curve > 1 + 1e-5, axis=1))
                          for basis, curve in curves.items()}
    curves = {basis: np.clip(curve, 0, 1) for basis, curve in curves.items()}
    return curves, supported.sum(axis=1), exceeded_unit_norm


def load_results(data, image_count):
    shards = sorted(data.glob('shard_*.npz'))
    if not shards:
        raise ValueError(f'No shard_*.npz in {data}. The server data directory is required.')

    bases = ['early_mean', *(f'rank_{rank}' for rank in RANKS)]
    controls = [BASELINE, ('patch_gram', 'final_step_distance'), ('block_5', 'cosine_return')]
    metrics = ['projection_return', 'normalized_return', 'final_residual']
    keys = [*controls, *((basis, metric) for basis in bases for metric in metrics)]
    scores = {key: np.full(image_count, np.nan) for key in keys}
    profiles = {basis: np.full((image_count, BLOCKS - EARLY_ANCHORS), np.nan) for basis in bases}
    clipped = dict.fromkeys(bases, 0)
    effective_ranks = np.zeros(image_count, dtype=np.int8)
    seen = np.zeros(image_count, dtype=bool)

    for number, path in enumerate(shards, 1):
        try:
            with np.load(path) as shard:
                indices = shard['indices']
                depth = shard_value(shard, 'rigid_noise', 'depth_original')
                baseline = shard['rigid_noise__final_cls']
            if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0) or np.any(indices >= image_count)):
                raise ValueError('Invalid manifest indices')
            if np.unique(indices).size != indices.size or seen[indices].any():
                raise ValueError('Duplicate manifest indices')
            if depth.shape != (indices.size, BLOCKS, BLOCKS) or baseline.shape != (indices.size,):
                raise ValueError('Unexpected Patch Gram depth or Gaussian final CLS array shape')
            if not np.isfinite(depth).all() or not np.isfinite(baseline).all():
                raise ValueError('Nonfinite Patch Gram or Gaussian final CLS score')

            curves, ranks, exceeded = early_projections(depth)
            if (ranks == 0).any():
                raise ValueError('Early Patch Gram kernel has no resolvable positive eigenvalues')
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f'{path}: {exc}') from exc

        final_similarity = np.clip(depth[:, -2, -1].astype(np.float64), -1, 1)
        step = np.sqrt(2 * (1 - final_similarity))
        scores[BASELINE][indices] = baseline
        scores['patch_gram', 'final_step_distance'][indices] = step
        scores['block_5', 'cosine_return'][indices] = depth[:, 4, -1] - depth[:, 4, -2]
        for basis, curve in curves.items():
            gain = curve[:, -1] - curve[:, -2]
            profiles[basis][indices] = curve
            scores[basis, 'projection_return'][indices] = gain
            scores[basis, 'normalized_return'][indices] = np.divide(gain, step, out=np.full_like(gain, np.nan),
                                                                   where=step > 0)
            scores[basis, 'final_residual'][indices] = 1 - curve[:, -1]
            clipped[basis] += exceeded[basis]
        effective_ranks[indices] = ranks
        seen[indices] = True
        if number % 1000 == 0 or number == len(shards):
            print(f'Read {number}/{len(shards)} shards', flush=True)

    if not seen.all():
        raise ValueError(f'Missing scores for {(~seen).sum()} manifest rows in {data}')
    audit = {
        'images': image_count,
        'shards': len(shards),
        'early_blocks': list(range(1, EARLY_ANCHORS + 1)),
        'projection_ranks': RANKS,
        'effective_rank_counts': np.bincount(effective_ranks, minlength=EARLY_ANCHORS + 1).tolist(),
        'images_with_projection_above_1_plus_1e_5_before_clipping': clipped,
    }
    return scores, profiles, audit


def write_summary(path, scores, groups, fake):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['basis', 'metric', 'generator', 'fake_if', 'n_real', 'n_fake', 'n_unscored',
                         'real_mean', 'fake_mean', 'auroc', 'tpr_at_1pct_fpr', 'delta_auroc_vs_rigid'])
        for (basis, metric), values in scores.items():
            lower = metric in LOWER_IS_FAKE
            direction = 'lower' if lower else 'higher'
            valid = np.isfinite(values)
            per_generator = []
            for generator, group in groups.items():
                mask = group & valid
                labels = fake[mask]
                raw = values[mask]
                oriented = -raw if lower else raw
                real, generated = oriented[~labels], oriented[labels]
                auc = tpr = delta = np.nan
                if real.size and generated.size:
                    auc = roc_auc_score(labels, oriented)
                    threshold = np.quantile(real, .99, method='higher')
                    tpr = np.mean(generated > threshold)
                    delta = auc - roc_auc_score(labels, scores[BASELINE][mask])
                stats = [mean_or_missing(raw[~labels]), mean_or_missing(raw[labels]), auc, tpr, delta]
                per_generator.append(stats)
                writer.writerow([basis, metric, generator, direction, real.size, generated.size,
                                 (group & ~valid).sum(), *(csv_value(v) for v in stats)])
            macro = np.mean(per_generator, axis=0)
            writer.writerow([basis, metric, 'macro', direction, (valid & ~fake).sum(), (valid & fake).sum(),
                             (~valid).sum(), *(csv_value(v) for v in macro)])
            auc = f'{macro[2]:.4f}' if np.isfinite(macro[2]) else 'unavailable'
            print(f'{basis} | {metric} | macro AUROC {auc}')


def write_profile_report(output, profiles, groups, fake):
    blocks = np.arange(EARLY_ANCHORS + 1, BLOCKS + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    with (output / 'projection_by_block.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['basis', 'generator', 'block', 'real_mean', 'fake_mean', 'real_minus_fake'])
        for ax, (basis, curve) in zip(axes.flat, profiles.items()):
            valid = np.isfinite(curve).all(axis=1)
            means = {
                generator: [mean_or_missing(curve[group & valid & (fake == label)]) for label in (False, True)]
                for generator, group in groups.items()
            }
            means['macro'] = np.mean(list(means.values()), axis=0)
            for generator, (real, generated) in means.items():
                for block, r, f in zip(blocks, real, generated):
                    writer.writerow([basis, generator, block, csv_value(r), csv_value(f), csv_value(r - f)])
            real, generated = means['macro']
            ax.plot(blocks, real, label='Real')
            ax.plot(blocks, generated, label='Fake')
            ax.set_title(basis.replace('_', ' '))
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.supxlabel('Block')
    fig.supylabel('Projection energy')
    fig.suptitle('Patch Gram projection onto early relations (blocks 1–8)')
    fig.tight_layout()
    fig.savefig(output / 'projection_curves.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Analyze early Patch Gram subspaces using saved Evolution shards.')
    parser.add_argument('--run', required=True, type=Path, help='Evolution run directory containing data/')
    args = parser.parse_args()
    data = args.run / 'data'
    try:
        rows = read_image_manifest(data / 'manifest.csv')
        scores, profiles, audit = load_results(data, len(rows))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    output = args.run / 'report' / 'analysis3'
    output.mkdir(parents=True, exist_ok=True)
    fake = np.array([row['label'] == 'fake' for row in rows])
    generators = np.array([row['generator'] for row in rows])
    groups = {generator: generators == generator for generator in sorted(set(generators))}
    write_scores(output / 'scores.csv', rows, scores)
    write_summary(output / 'summary.csv', scores, groups, fake)
    write_profile_report(output, profiles, groups, fake)
    (output / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(f'Analyzed {len(rows)} images. Saved to {output}')


if __name__ == '__main__':
    main()
