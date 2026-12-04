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
from dataset import read_image_manifest


BLOCKS = 24
EARLY_ANCHORS = 8
RETURN_METRICS = ('normalized_return_1_to_8', 'raw_return_1_to_8', 'final_step_distance')
TIMING_METRICS = ('timing_wasserstein', 'timing_signed_shift')


def patch_gram_return(similarity):
    """Measure the 23→24 return to each earlier block, with step length as a control."""
    anchor_cosines = similarity[:, :BLOCKS - 2, -2:].astype(np.float64)
    step_cosines = similarity[:, -2, -1].astype(np.float64)
    if not np.isfinite(anchor_cosines).all() or not np.isfinite(step_cosines).all():
        raise ValueError('Nonfinite Patch Gram similarities')
    anchor_distances = np.sqrt(2 * (1 - np.clip(anchor_cosines, -1, 1)))
    raw_return = anchor_distances[:, :, 0] - anchor_distances[:, :, 1]
    step = np.sqrt(2 * (1 - np.clip(step_cosines, -1, 1)))
    normalized = np.divide(raw_return, step[:, None], out=np.full_like(raw_return, np.nan),
                           where=step[:, None] > 0)
    return normalized, raw_return[:, :EARLY_ANCHORS].mean(axis=1), step


def patch_timing_profile(steps):
    if not np.isfinite(steps).all():
        raise ValueError('Nonfinite CLS–Patch transition distances')
    # Average across fixed CLS blocks, then normalize each image over its 23 Patch transitions.
    distances = np.clip(steps, 0, 2).mean(axis=1, dtype=np.float64)
    total = distances.sum(axis=1, keepdims=True)
    return np.divide(distances, total, out=np.full_like(distances, np.nan), where=total > 0)


def load_results(data, image_count, views):
    shards = sorted(data.glob('shard_*.npz'))
    if not shards:
        raise ValueError(f'No shard_*.npz in {data}. The server data directory is required.')
    conditions = ['original', *views]
    return_curves = {view: np.full((image_count, BLOCKS - 2), np.nan) for view in conditions}
    scores = {(view, name): np.full(image_count, np.nan) for view in conditions for name in RETURN_METRICS}
    scores.update({(view, name): np.full(image_count, np.nan) for view in views for name in TIMING_METRICS})
    seen = np.zeros(image_count, dtype=bool)
    transition_numbers = np.arange(1, BLOCKS)

    for number, path in enumerate(shards, 1):
        try:
            with np.load(path) as shard:
                indices = shard['indices']
                if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                        or np.any(indices < 0) or np.any(indices >= image_count)):
                    raise ValueError('Invalid manifest indices')
                if np.unique(indices).size != indices.size or seen[indices].any():
                    raise ValueError('Duplicate manifest indices')
                depth_shape = (indices.size, BLOCKS, BLOCKS)
                step_shape = (indices.size, BLOCKS, BLOCKS - 1)

                original_steps = shard_value(shard, views[0], 'map_patch_step_original')
                if original_steps.shape != step_shape:
                    raise ValueError(f'Expected original CLS–Patch array of shape {step_shape}')
                original_profile = patch_timing_profile(original_steps)

                for view in conditions:
                    depth = (shard_value(shard, views[0], 'depth_original') if view == 'original'
                             else shard[f'{view}__depth_changed'])
                    if depth.shape != depth_shape:
                        raise ValueError(f'Expected {view} Patch Gram depth array of shape {depth_shape}')
                    curve, raw, step = patch_gram_return(depth)
                    return_curves[view][indices] = curve
                    scores[view, RETURN_METRICS[0]][indices] = curve[:, :EARLY_ANCHORS].mean(axis=1)
                    scores[view, RETURN_METRICS[1]][indices] = raw
                    scores[view, RETURN_METRICS[2]][indices] = step

                for view in views:
                    steps = shard[f'{view}__map_patch_step_changed']
                    if steps.shape != step_shape:
                        raise ValueError(f'Expected {view} CLS–Patch array of shape {step_shape}')
                    shift = patch_timing_profile(steps) - original_profile
                    # With unit block spacing, W1 is the sum of absolute CDF gaps.
                    scores[view, TIMING_METRICS[0]][indices] = np.abs(np.cumsum(shift, axis=1)[:, :-1]).sum(axis=1)
                    scores[view, TIMING_METRICS[1]][indices] = shift @ transition_numbers
        except (KeyError, ValueError) as exc:
            raise ValueError(f'{path}: {exc}') from exc

        seen[indices] = True
        if number % 1000 == 0 or number == len(shards):
            print(f'Read {number}/{len(shards)} shards', flush=True)

    if not seen.all():
        raise ValueError(f'Missing scores for {(~seen).sum()} manifest rows in {data}')
    return scores, return_curves


def mean_or_missing(values):
    return values.mean(axis=0) if len(values) else np.full(values.shape[1:], np.nan)


def csv_value(value):
    return value if np.isfinite(value) else ''


def write_scores(path, rows, scores):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['index', 'path', 'generator', 'label',
                         *(f'{view}__{metric}' for view, metric in scores)])
        for index, (row, values) in enumerate(zip(rows, zip(*scores.values()))):
            writer.writerow([index, row['path'], row['generator'], row['label'], *(csv_value(v) for v in values)])


def write_summary(path, scores, groups, fake):
    macro_means = {}
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['view', 'metric', 'generator', 'n_real', 'n_fake', 'n_unscored',
                         'real_mean', 'fake_mean', 'auroc_fake_higher'])
        for (view, metric), values in scores.items():
            valid = np.isfinite(values)
            stats = []
            for generator, group in groups.items():
                mask = group & valid
                real = values[mask & ~fake]
                generated = values[mask & fake]
                auc = roc_auc_score(fake[mask], values[mask]) if real.size and generated.size else np.nan
                means = (mean_or_missing(real), mean_or_missing(generated), auc)
                stats.append(means)
                writer.writerow([view, metric, generator, real.size, generated.size, (group & ~valid).sum(),
                                 *(csv_value(value) for value in means)])
            macro = np.mean(stats, axis=0)
            macro_means[view, metric] = macro[:2]
            writer.writerow([view, metric, 'macro', (valid & ~fake).sum(), (valid & fake).sum(),
                             (~valid).sum(), *(csv_value(value) for value in macro)])
    return macro_means


def write_return_report(output, curves, groups, fake):
    anchors = np.arange(1, BLOCKS - 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    with (output / 'return_by_anchor.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['view', 'generator', 'anchor_block', 'real_mean', 'fake_mean', 'real_minus_fake'])
        for view, curve in curves.items():
            valid = np.isfinite(curve).all(axis=1)
            generator_means = {
                generator: [mean_or_missing(curve[group & valid & (fake == label)]) for label in (False, True)]
                for generator, group in groups.items()
            }
            generator_means['macro'] = np.mean(list(generator_means.values()), axis=0)
            for generator, (real, generated) in generator_means.items():
                for anchor, r, f in zip(anchors, real, generated):
                    writer.writerow([view, generator, anchor, csv_value(r), csv_value(f), csv_value(r - f)])
            real, generated = generator_means['macro']
            ax.plot(anchors, real - generated, label=view)
    ax.axvspan(1, EARLY_ANCHORS, alpha=.10, color='gray')
    ax.axhline(0, color='gray', linewidth=.8)
    ax.set(title='Patch Gram return at 23→24', xlabel='Earlier block used as anchor',
           ylabel='Normalized return (Real − Fake)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'return_by_anchor.png', dpi=160)
    plt.close(fig)


def plot_timing(output, views, macro_means):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    positions = np.arange(len(views))
    for ax, metric, title in zip(axes, TIMING_METRICS, ('Wasserstein distance', 'Signed shift (positive = later)')):
        real, fake = np.array([macro_means[view, metric] for view in views]).T
        ax.barh(positions - .18, real, height=.36, label='Real')
        ax.barh(positions + .18, fake, height=.36, label='Fake')
        ax.set(yticks=positions, yticklabels=views, xlabel='Transition blocks', title=title)
        ax.axvline(0, color='gray', linewidth=.8)
    axes[0].invert_yaxis()
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / 'timing_shift.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Analyze Patch Gram return and CLS–Patch timing shifts from saved shards.')
    parser.add_argument('--run', required=True, type=Path, help='Evolution run directory containing data/')
    args = parser.parse_args()
    data = args.run / 'data'
    try:
        views = json.loads((data / 'config.json').read_text(encoding='utf-8'))['views']
        if not views:
            raise ValueError('At least one perturbation view is required')
        rows = read_image_manifest(data / 'manifest.csv')
        scores, curves = load_results(data, len(rows), views)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    output = args.run / 'report' / 'analysis2'
    output.mkdir(parents=True, exist_ok=True)
    fake = np.array([row['label'] == 'fake' for row in rows])
    generators = np.array([row['generator'] for row in rows])
    groups = {generator: (generators == generator) for generator in sorted(set(generators))}
    write_scores(output / 'scores.csv', rows, scores)
    macro_means = write_summary(output / 'summary.csv', scores, groups, fake)
    write_return_report(output, curves, groups, fake)
    plot_timing(output, views, macro_means)
    print(f'Analyzed {len(rows)} images. Saved to {output}')


if __name__ == '__main__':
    main()
