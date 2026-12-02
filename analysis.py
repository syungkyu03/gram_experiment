import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

from dataset import read_image_manifest


def shard_value(shard, view, metric):
    original_key = f'original__{metric}'
    return shard[original_key if original_key in shard else f'{view}__{metric}']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run)
    data = run / 'data'
    report = run / 'report'
    config = json.loads((data / 'config.json').read_text(encoding='utf-8'))
    rows = read_image_manifest(data / 'manifest.csv')
    shards = sorted(data.glob('shard_*.npz'))
    if not shards:
        raise ValueError('No completed shards found')
    seen = []
    for path in shards:
        with np.load(path) as shard:
            seen.extend(shard['indices'].tolist())
    if sorted(seen) != list(range(len(rows))):
        raise ValueError('Shards are incomplete or contain duplicate indices')
    labels = np.array([row['label'] == 'fake' for row in rows])
    generators = np.array([row['generator'] for row in rows])
    baseline = np.empty(len(rows), dtype=np.float32)
    for path in shards:
        with np.load(path) as shard:
            baseline[shard['indices']] = shard['rigid_noise__final_cls']
    if not np.isfinite(baseline).all():
        raise ValueError('Nonfinite RIGID-style baseline')
    figures = report / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    (report / 'audit.json').unlink(missing_ok=True)
    with (report / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['view', 'metric', 'generator', 'block', 'patch_block', 'auroc'])
        for view in config['views']:
            for metric in ('final_cls', 'cls_change', 'gram_cos', 'gram_l1', 'gram_rmse',
                           'gram_norm_drop', 'block_gram_cos', 'block_gram_l1', 'block_gram_norm_drop'):
                chunks = []
                for path in shards:
                    with np.load(path) as shard:
                        chunks.append(shard[f'{view}__{metric}'])
                values = np.concatenate(chunks, axis=0)
                ordered = np.empty_like(values)
                ordered[np.asarray(seen)] = values
                if not np.isfinite(ordered).all():
                    raise ValueError(f'Nonfinite values in {view}/{metric}')
                if ordered.ndim == 1:
                    ordered = ordered[:, None]
                if metric in ('final_cls', 'gram_cos', 'gram_rmse', 'block_gram_cos'):
                    with (report / f'{view}_{metric}_distributions.csv').open('w', newline='', encoding='utf-8') as dist_file:
                        dist = csv.writer(dist_file)
                        dist.writerow(['generator', 'block', 'bin_left', 'bin_right', 'real_fraction', 'fake_fraction', 'overlap'])
                        for generator in sorted(set(generators)):
                            real = (generators == generator) & ~labels
                            fake = (generators == generator) & labels
                            if not real.any() or not fake.any():
                                continue
                            for block in range(ordered.shape[1]):
                                combined = ordered[real | fake, block]
                                edges = np.histogram_bin_edges(combined, bins=64)
                                real_hist = np.histogram(ordered[real, block], bins=edges)[0] / real.sum()
                                fake_hist = np.histogram(ordered[fake, block], bins=edges)[0] / fake.sum()
                                overlap_value = np.minimum(real_hist, fake_hist).sum()
                                for i in range(len(real_hist)):
                                    dist.writerow([generator, block + 1, edges[i], edges[i + 1], real_hist[i], fake_hist[i], overlap_value])
                if metric in ('gram_cos', 'gram_rmse'):
                    overlap_path = report / f'{view}_{metric}_overlap.csv'
                    with overlap_path.open('w', newline='', encoding='utf-8') as overlap_file:
                        overlap = csv.writer(overlap_file)
                        overlap.writerow(['generator', 'block', 'target_fpr', 'baseline_threshold', 'gram_threshold',
                                          'both', 'baseline_only', 'gram_only', 'neither', 'n_fake'])
                        for generator in sorted(set(generators)):
                            group = generators == generator
                            real = group & ~labels
                            fake = group & labels
                            if not real.any() or not fake.any():
                                continue
                            base_threshold = np.quantile(baseline[real], .99, method='higher')
                            base_detected = baseline[fake] > base_threshold
                            for block in range(ordered.shape[1]):
                                threshold = np.quantile(ordered[real, block], .99, method='higher')
                                detected = ordered[fake, block] > threshold
                                overlap.writerow([generator, block + 1, .01, base_threshold, threshold,
                                                  np.sum(base_detected & detected), np.sum(base_detected & ~detected),
                                                  np.sum(~base_detected & detected), np.sum(~base_detected & ~detected), fake.sum()])
                all_aucs = []
                for generator in sorted(set(generators)):
                    mask = generators == generator
                    if np.unique(labels[mask]).size != 2:
                        continue
                    per_generator = []
                    for block in range(ordered.shape[1]):
                        auc = roc_auc_score(labels[mask], ordered[mask, block])
                        per_generator.append(auc)
                        writer.writerow([view, metric, generator, block + 1, '', auc])
                    all_aucs.append(per_generator)
                if len(all_aucs) == len(set(generators)):
                    for block, auc in enumerate(np.mean(all_aucs, axis=0), 1):
                        writer.writerow([view, metric, 'macro', block, '', auc])
                if metric in ('gram_cos', 'gram_rmse', 'gram_norm_drop', 'cls_change'):
                    fig, ax = plt.subplots()
                    for label, title in ((False, 'Real'), (True, 'Fake')):
                        samples = ordered[labels == label]
                        median = np.median(samples, axis=0)
                        low, high = np.percentile(samples, [25, 75], axis=0)
                        x = np.arange(1, len(median) + 1)
                        ax.plot(x, median, label=title)
                        ax.fill_between(x, low, high, alpha=.15)
                    ax.set(xlabel='Block', ylabel=metric, title=f'{view} | {metric}')
                    ax.legend()
                    fig.tight_layout()
                    fig.savefig(figures / f'{view}_{metric}.png', dpi=160)
                    plt.close(fig)
                    if metric in ('gram_cos', 'gram_rmse'):
                        fig, ax = plt.subplots()
                        for label, title in ((False, 'Real'), (True, 'Fake')):
                            changes = np.diff(ordered[labels == label], axis=1)
                            ax.plot(np.arange(2, ordered.shape[1] + 1), np.median(changes, axis=0), label=title)
                        ax.set(xlabel='Block', ylabel='Median score change from previous block', title=f'{view} | {metric}')
                        ax.axhline(0, color='gray', linewidth=.8)
                        ax.legend()
                        fig.tight_layout()
                        fig.savefig(figures / f'{view}_{metric}_step.png', dpi=160)
                        plt.close(fig)
            for metric in ('map_rmse', 'map_cos', 'map_centered'):
                chunks = []
                for path in shards:
                    with np.load(path) as shard:
                        chunks.append(shard[f'{view}__{metric}'])
                values = np.concatenate(chunks, axis=0)
                ordered = np.empty_like(values)
                ordered[np.asarray(seen)] = values
                if not np.isfinite(ordered).all():
                    raise ValueError(f'Nonfinite values in {view}/{metric}')
                all_maps = []
                for generator in sorted(set(generators)):
                    mask = generators == generator
                    if np.unique(labels[mask]).size != 2:
                        continue
                    shape = ordered.shape[1:]
                    group_scores = ordered[mask].reshape(mask.sum(), -1)
                    positive = labels[mask]
                    ranks = rankdata(group_scores, axis=0, method='average')
                    n_positive = positive.sum()
                    n_negative = len(positive) - n_positive
                    aucs = ((ranks[positive].sum(axis=0) - n_positive * (n_positive + 1) / 2)
                            / (n_positive * n_negative)).reshape(shape)
                    all_maps.append(aucs)
                    for cls_block in range(shape[0]):
                        for patch_block in range(shape[1]):
                            writer.writerow([view, metric, generator, cls_block + 1, patch_block + 1, aucs[cls_block, patch_block]])
                    np.save(figures / f'{view}_{metric}_{generator}.npy', aucs)
                    fig, ax = plt.subplots()
                    image = ax.imshow(aucs, vmin=0, vmax=1, origin='lower', cmap='viridis',
                                      extent=(.5, shape[1] + .5, .5, shape[0] + .5))
                    fig.colorbar(image, ax=ax, label='AUROC (fake higher)')
                    ax.set(xlabel='Patch block index', ylabel='CLS block index', title=f'{generator} | {view} | {metric}')
                    fig.tight_layout()
                    fig.savefig(figures / f'{view}_{metric}_{generator}.png', dpi=160)
                    plt.close(fig)
                if len(all_maps) == len(set(generators)):
                    macro = np.mean(all_maps, axis=0)
                    for cls_block in range(macro.shape[0]):
                        for patch_block in range(macro.shape[1]):
                            writer.writerow([view, metric, 'macro', cls_block + 1, patch_block + 1, macro[cls_block, patch_block]])
                    np.save(figures / f'{view}_{metric}_macro.npy', macro)
                    fig, ax = plt.subplots()
                    image = ax.imshow(macro, vmin=0, vmax=1, origin='lower', cmap='viridis',
                                      extent=(.5, macro.shape[1] + .5, .5, macro.shape[0] + .5))
                    fig.colorbar(image, ax=ax, label='Macro AUROC (fake higher)')
                    ax.set(xlabel='Patch block index', ylabel='CLS block index', title=f'Macro | {view} | {metric}')
                    fig.tight_layout()
                    fig.savefig(figures / f'{view}_{metric}_macro.png', dpi=160)
                    plt.close(fig)
            for metric in ('depth_original', 'depth_changed', 'hist_original', 'hist_changed', 'hist_delta',
                           'map_cls_step_original', 'map_cls_step_changed', 'map_patch_step_original', 'map_patch_step_changed'):
                sums = {}
                counts = {}
                for path in shards:
                    with np.load(path) as shard:
                        indices = shard['indices']
                        values = shard_value(shard, view, metric)
                        for generator in sorted(set(generators[indices])):
                            for label in (False, True):
                                mask = (generators[indices] == generator) & (labels[indices] == label)
                                if not mask.any():
                                    continue
                                key = (generator, 'fake' if label else 'real')
                                sums[key] = sums.get(key, 0) + values[mask].sum(axis=0, dtype=np.float64)
                                counts[key] = counts.get(key, 0) + int(mask.sum())
                for (generator, label), total in sums.items():
                    average = total / counts[generator, label]
                    np.save(figures / f'{view}_{metric}_{generator}_{label}.npy', average)
                    if metric.startswith('depth_'):
                        fig, ax = plt.subplots()
                        image = ax.imshow(average, origin='lower', vmin=-1, vmax=1, cmap='viridis')
                        fig.colorbar(image, ax=ax, label='Gram cosine similarity')
                        ax.set(xlabel='Block index', ylabel='Block index', title=f'{generator} | {label} | {view}')
                        fig.tight_layout()
                        fig.savefig(figures / f'{view}_{metric}_{generator}_{label}.png', dpi=140)
                        plt.close(fig)
                    elif metric.startswith('hist_'):
                        totals = average.sum(axis=-1, keepdims=True)
                        proportions = np.divide(average, totals, out=np.zeros_like(average), where=totals != 0)
                        np.save(figures / f'{view}_{metric}_{generator}_{label}_proportions.npy', proportions)
                        fig, ax = plt.subplots()
                        image = ax.imshow(proportions, origin='lower', aspect='auto', cmap='viridis')
                        fig.colorbar(image, ax=ax, label='Fraction of patch pairs')
                        bounds = (-2, 2) if metric == 'hist_delta' else (-1, 1)
                        ax.set_xticks([0, 8, 16, 24, 31], [f'{bounds[0] + i * (bounds[1] - bounds[0]) / 32:.1f}' for i in (0, 8, 16, 24, 31)])
                        ax.set(xlabel='Similarity or change', ylabel='Block index', title=f'{generator} | {label} | {view} | {metric}')
                        fig.tight_layout()
                        fig.savefig(figures / f'{view}_{metric}_{generator}_{label}.png', dpi=140)
                        plt.close(fig)
                    elif metric.startswith('map_'):
                        fig, ax = plt.subplots()
                        image = ax.imshow(average, origin='lower', aspect='auto', cmap='viridis')
                        fig.colorbar(image, ax=ax, label='Mean cosine distance')
                        ax.set(xlabel='Patch block index', ylabel='CLS block index', title=f'{generator} | {label} | {view} | {metric}')
                        fig.tight_layout()
                        fig.savefig(figures / f'{view}_{metric}_{generator}_{label}.png', dpi=140)
                        plt.close(fig)
            print(f'Analyzed {view}', flush=True)
    with (report / 'summary.csv').open(newline='', encoding='utf-8') as file:
        comparisons = {}
        for row in csv.DictReader(file):
            key = (row['view'], row['metric'], row['block'], row['patch_block'])
            comparisons.setdefault(key, {})[row['generator']] = row['auroc']
    for view in config['views']:
        fig, ax = plt.subplots()
        for metric in ('gram_cos', 'gram_rmse', 'cls_change'):
            points = [(int(key[2]), float(values['macro'])) for key, values in comparisons.items()
                      if key[0] == view and key[1] == metric and not key[3] and 'macro' in values]
            points.sort()
            if points:
                ax.plot([item[0] for item in points], [item[1] for item in points], label=metric)
        ax.axhline(.5, color='gray', linestyle='--', linewidth=.8)
        ax.set(xlabel='Block', ylabel='Macro AUROC', ylim=(0, 1), title=f'{view} | block AUROC')
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f'{view}_block_auroc.png', dpi=160)
        plt.close(fig)
    names = sorted(set(generators))
    with (report / 'comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['view', 'metric', 'block', 'patch_block', *names, 'macro'])
        for key, values in comparisons.items():
            writer.writerow([*key, *(values.get(name, '') for name in names), values.get('macro', '')])
    (report / 'audit.json').write_text(json.dumps({'images': len(rows), 'shards': len(shards), 'complete': True,
                                                   'manifest': str(data / 'manifest.csv')}, indent=2), encoding='utf-8')
    (report / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    for folder in (data, report):
        size = sum(path.stat().st_size for path in folder.rglob('*') if path.is_file())
        print(f'{folder}: {size / 1024**2:.1f} MiB', flush=True)


if __name__ == '__main__':
    main()
