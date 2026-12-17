"""Analyze cross-resolution Gram runs and optionally render selected examples."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_auc_score, roc_curve

from dataset import MANIFEST_FIELDS, read_image_manifest
from experiment_cr import COMPARISONS, GRID, METRICS, PRIMARY


MAIN = f'cross_resolution__{PRIMARY}'
RIGID = 'RIGID-style L/512'


def image_key(row):
    return row['path'], row['generator'], row['label']


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def load_run(run):
    data = run / 'data'
    config = json.loads((data / 'config.json').read_text(encoding='utf-8'))
    if (config.get('schema') != 1 or tuple(config['metrics']) != METRICS
            or tuple(config['comparisons']) not in (COMPARISONS, COMPARISONS[:1])):
        raise ValueError(f'Unsupported cross-resolution score schema in {data}')
    manifest = read_image_manifest(data / 'manifest.csv')
    shape = (len(config['comparisons']), len(config['stages']), len(METRICS))
    values = np.empty((len(manifest), *shape), dtype=np.float32)
    sizes = np.empty((len(manifest), 2), dtype=np.int32)
    seen = np.zeros(len(manifest), dtype=bool)
    for path in sorted(data.glob('shard_*.npz')):
        with np.load(path) as shard:
            indices, score, size = (shard[k] for k in ('indices', 'scores', 'native_sizes'))
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                or np.any(indices < 0) or np.any(indices >= len(manifest))
                or len(np.unique(indices)) != len(indices) or seen[indices].any()
                or score.shape != (len(indices), *shape) or size.shape != (len(indices), 2)
                or not np.isfinite(score).all() or not np.isfinite(size).all() or np.any(size <= 0)):
            raise ValueError(f'Invalid or duplicate records in {path}')
        seen[indices] = True
        values[indices], sizes[indices] = score, size
    if not seen.all():
        raise ValueError(f'{data}: {int((~seen).sum()):,} images are missing')
    curves = {f'{comparison}__{metric}': values[:, i, :, j]
              for i, comparison in enumerate(config['comparisons'])
              for j, metric in enumerate(METRICS)}
    if 'resolution_control' in config['comparisons']:
        curves['detail_excess__gram_mse'] = curves[MAIN] - curves['resolution_control__gram_mse']
    return config, manifest, sizes, curves


def read_baseline(path, column, rows):
    keys = {image_key(row) for row in rows}
    values = {}
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not {'path', 'generator', 'label', column}.issubset(reader.fieldnames or ()):
            raise ValueError(f'{path}: missing baseline key or score column {column!r}')
        for row in reader:
            key = image_key(row)
            if key not in keys:
                continue
            if key in values:
                raise ValueError(f'{path}: multiple scores for {key}. Use a CSV with one view per image.')
            values[key] = float(row[column])
    if len(values) != len(rows) or not np.isfinite(list(values.values())).all():
        raise ValueError(f'{path}: baseline requires a finite score for every image '
                         f'({len(values):,}/{len(rows):,} rows matched)')
    return np.array([values[image_key(row)] for row in rows])


def read_evolution(data, rows):
    manifest = read_image_manifest(data / 'manifest.csv')
    positions = {image_key(row): i for i, row in enumerate(manifest)}
    wanted = np.array([positions[image_key(row)] for row in rows])
    gaussian_cls = np.full(len(manifest), np.nan)
    gaussian_gram = np.full(len(manifest), np.nan)
    for path in sorted(data.glob('shard_*.npz')):
        with np.load(path) as shard:
            ids = shard['indices']
            gram = shard['rigid_noise__gram_l1']
            cls = shard['rigid_noise__final_cls']
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or np.any(ids < 0) or np.any(ids >= len(manifest))
                or len(np.unique(ids)) != len(ids) or np.isfinite(gaussian_cls[ids]).any()
                or gram.shape != (len(ids), 24) or cls.shape != ids.shape
                or not np.isfinite(gram).all() or not np.isfinite(cls).all()):
            raise ValueError(f'{path}: invalid ViT-L Evolution baseline shard')
        gaussian_cls[ids], gaussian_gram[ids] = cls, gram[:, -1]
    if not np.isfinite(gaussian_cls[wanted]).all():
        raise ValueError(f'{data}: incomplete Evolution baseline coverage')
    return {RIGID: gaussian_cls[wanted], 'Noise Patch Gram L1 (pre-LN)': gaussian_gram[wanted]}


def groups_for(rows):
    labels = np.array([row['label'] == 'fake' for row in rows])
    names = np.array([row['generator'] for row in rows])
    return labels, {name: np.flatnonzero(names == name) for name in sorted(set(names))}


def report_metrics(labels, values):
    fpr, tpr, _ = roc_curve(labels, values, drop_intermediate=False)
    return (auc(fpr, tpr), tpr[fpr <= .01].max(), tpr[fpr <= .05].max())


def summaries(scores, labels, groups):
    summary = []
    macros = {}
    for name, values in scores.items():
        per_generator = []
        for generator, indices in groups.items():
            local = labels[indices]
            if not local.any() or local.all():
                continue
            v = values[indices]
            r, f = v[~local], v[local]
            stats = (r.mean(), f.mean(), f.mean() - r.mean(), *report_metrics(local, v))
            per_generator.append(stats)
            summary.append((name, generator, len(r), len(f), *stats, stats[3]))
        if per_generator:
            avg = np.mean(per_generator, axis=0)
            covered = [indices for indices in groups.values() if 0 < labels[indices].sum() < len(indices)]
            used = np.concatenate(covered)
            worst = min(s[3] for s in per_generator)
            macros[name] = (*avg, worst)
            summary.append((name, 'macro', int((~labels[used]).sum()), int(labels[used].sum()), *avg, worst))
    return summary, macros


SUMMARY_FIELDS = ('method', 'generator', 'n_real', 'n_fake', 'real_mean', 'fake_mean',
                  'fake_minus_real', 'auroc', 'tpr_at_1pct_fpr', 'tpr_at_5pct_fpr', 'worst_auroc')


def bootstrap(scores, labels, groups, replicates, seed):
    # Evaluate weighted AUROC with the original score ranks. Resample each generator and class,
    # using the same draw for every method so differences are paired.
    names = list(scores)
    rng = np.random.default_rng(seed)
    macros = np.zeros((replicates, len(names)))
    for indices in groups.values():
        real, fake = indices[~labels[indices]], indices[labels[indices]]
        n_real, n_fake = len(real), len(fake)
        ranks = [np.unique(values[np.r_[real, fake]], return_inverse=True)[1]
                 for values in scores.values()]
        rank_counts = [rank.max() + 1 for rank in ranks]
        for i in range(replicates):
            real_draw = rng.integers(n_real, size=n_real)
            fake_draw = rng.integers(n_fake, size=n_fake) + n_real
            for j, rank in enumerate(ranks):
                weights = np.bincount(rank[real_draw], minlength=rank_counts[j])
                selected = rank[fake_draw]
                macros[i, j] += (weights.cumsum()[selected] - .5 * weights[selected]).sum() / (n_real * n_fake)
    macros /= len(groups)
    for j, name in enumerate(names):
        yield (name, 'macro_auroc', *np.quantile(macros[:, j], [.025, .975]))
        if j:
            yield (name, 'main_minus_method', *np.quantile(macros[:, 0] - macros[:, j], [.025, .975]))


def native_bins(sizes):
    short = sizes.min(1)
    exact_bands = np.select([short < 256, short < 512, short == 512], ['<256', '256–511', '512'],
                            default='>512')
    # Match both native width and height, within quarter-octave bins and generator.
    match_bins = np.floor(4 * np.log2(sizes)).astype(int)
    return exact_bands, match_bins


def native_analysis(output, labels, groups, sizes, scores, seed):
    bands, bins = native_bins(sizes)
    rng = np.random.default_rng(seed)
    matched = []
    counts = []
    for name, idx in groups.items():
        for band in sorted(set(bands[idx])):
            mask = bands[idx] == band
            counts.append((name, band, int((mask & ~labels[idx]).sum()), int((mask & labels[idx]).sum())))
        _, inverse = np.unique(bins[idx], axis=0, return_inverse=True)
        for bin_id in np.unique(inverse):
            subset = idx[inverse == bin_id]
            r, f = subset[~labels[subset]], subset[labels[subset]]
            n = min(len(r), len(f))
            if n:
                matched.extend(rng.choice(r, n, replace=False))
                matched.extend(rng.choice(f, n, replace=False))
    write_csv(output / 'native_size_counts.csv', ('generator', 'short_side_band', 'n_real', 'n_fake'), counts)
    result = []
    for band in ('<256', '256–511', '512', '>512', 'matched_width_height'):
        idx = np.array(sorted(matched), dtype=int) if band == 'matched_width_height' else np.flatnonzero(bands == band)
        if not idx.size:
            continue
        mask = np.isin(np.arange(len(labels)), idx)
        stats, _ = summaries(scores, labels, {name: v[mask[v]] for name, v in groups.items()})
        covered = sum(r[1] != 'macro' and r[0] == MAIN for r in stats)
        result.extend((band, covered, *row) for row in stats)
    write_csv(output / 'native_size_auroc.csv', ('subset', 'generators_covered', *SUMMARY_FIELDS), result)


def plots(output, stage_names, layer_stats, groups, scores, labels):
    x = np.arange(len(stage_names))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for method in (MAIN, 'cross_resolution__centered_mse', 'cross_resolution__residual_mse',
                   'cross_resolution__patch_cosine', 'cross_resolution__cls_cosine'):
        a = [r[7] for stage, *r in layer_stats if r[0] == method and r[1] == 'macro']
        if a:
            ax[0].plot(x, a, '.-', label=method.split('__')[-1])
    for generator in groups:
        a = [r[7] for stage, *r in layer_stats if r[0] == MAIN and r[1] == generator]
        if a:
            ax[1].plot(x, a, '.-', label=generator)
    for axis in ax:
        ticks = sorted(set([0, *range(3, len(x), 4), len(x)-1]))
        axis.set(xticks=ticks, xticklabels=[stage_names[i].replace('block_', '') for i in ticks],
                 xlabel='DINOv3 block', ylabel='AUROC', ylim=(0, 1))
        axis.axhline(.5, color='grey', lw=1, ls='--')
        axis.grid(alpha=.2)
        axis.legend(fontsize=7, ncol=2)
    ax[0].set_title('Cross-resolution scores')
    ax[1].set_title('Main Gram MSE by generator')
    fig.tight_layout()
    fig.savefig(output / 'auroc_by_block.png', dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, color in ((False, 'tab:blue'), (True, 'tab:orange')):
        values = scores[MAIN][labels == label]
        axes[0].hist(values, bins=np.histogram_bin_edges(scores[MAIN], bins=60),
                     weights=np.ones(len(values)) / len(values), histtype='step',
                     lw=1.7, label='Fake' if label else 'Real', color=color)
    axes[0].set(xlabel='Cross-resolution Gram MSE', ylabel='Fraction of images', title='Final LayerNorm')
    axes[0].legend()
    for method in (MAIN, 'cross_resolution__patch_cosine', 'cross_resolution__cls_cosine', RIGID):
        if method in scores:
            fpr, tpr, _ = roc_curve(labels, scores[method])
            axes[1].plot(fpr, tpr, label=method.split('__')[-1])
    axes[1].set(xlabel='Pooled false positive rate', ylabel='Pooled true positive rate',
                xlim=(0, .1), ylim=(0, 1), title='Low false positive rates')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'final_scores.png', dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    for j, cmp in enumerate((*COMPARISONS, 'detail_excess')):
        for label, col, line in [('real', 4, '--'), ('fake', 5, '-')]:
            a = [r[col] for stage, *r in layer_stats if r[0] == cmp+'__gram_mse' and r[1] == 'macro']
            if a:
                # Each condition uses the same color for the two labels.
                ax.plot(x, a, line, label=f'{cmp} | {label}', color=f'C{j}')
    ticks = sorted(set([0, *range(3, len(x), 4), len(x)-1]))
    ax.set(xticks=ticks, xticklabels=[stage_names[i].replace('block_', '') for i in ticks],
           xlabel='DINOv3 block', ylabel='Mean Gram MSE', title='Real and Fake by block and condition')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / 'mean_by_block.png', dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    width = .22
    for j, method in enumerate((MAIN, 'cross_resolution__patch_cosine', 'cross_resolution__cls_cosine', RIGID)):
        if method in scores:
            a = [roc_auc_score(labels[idx], scores[method][idx]) for idx in groups.values()]
            ax.bar(np.arange(len(a)) + (j-1.5)*width, a, width, label=method.split('__')[-1])
    ax.set(xticks=np.arange(len(groups)), xticklabels=list(groups), ylim=(0, 1), ylabel='AUROC')
    plt.setp(ax.get_xticklabels(), rotation=18, ha='right')
    ax.axhline(.5, color='grey', lw=1, ls='--')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'generator_auroc.png', dpi=155)
    plt.close(fig)


def render_examples(output, config, rows, scores, count, device):
    import torch
    from dotenv import load_dotenv
    from backbone import Backbone
    from experiment_cr import CrossResolutionImages, extract_aligned, gram_components, image_views

    labels, groups = groups_for(rows)
    chosen = {}
    for name, indices in groups.items():
        for label in (False, True):
            ids = indices[labels[indices] == label]
            ids = ids[np.argsort(scores[MAIN][ids], kind='stable')]
            for quantile in np.linspace(0, 1, count) if count > 1 else [.5]:
                chosen[int(ids[round(quantile * (len(ids)-1))])] = f'quantile_{quantile:g}'
    if RIGID in scores:
        for ids in groups.values():
            real, fake = ids[~labels[ids]], ids[labels[ids]]
            g = scores[MAIN] > np.quantile(scores[MAIN][real], .95)
            r = scores[RIGID] > np.quantile(scores[RIGID][real], .95)
            for name, selected, values in [('gram_only', fake[g[fake] & ~r[fake]], scores[MAIN]),
                                            ('rigid_only', fake[r[fake] & ~g[fake]], scores[RIGID])]:
                if len(selected):
                    index = int(selected[np.argmax(values[selected])])
                    chosen[index] = chosen.get(index, '') + ' ' + name
    dest = output / 'examples'
    dest.mkdir(exist_ok=True)
    load_dotenv(Path(__file__).resolve().parent / '.env')
    model = Backbone(device, backbone=config['backbone'])
    dataset = CrossResolutionImages(rows, config['jpeg_quality'])
    results = []
    with torch.inference_mode():
        for i, reason in sorted(chosen.items()):
            _, pixels, _ = dataset[i]
            image = pixels[None].to(device, dtype=torch.float32) / 255
            hi, low = [gram_components(extract_aligned(model, v, True)[0])[2][0].cpu().numpy()
                       for v in image_views(image, False)]
            delta = hi - low
            spatial = (delta ** 2).mean(axis=1).reshape(GRID, GRID)
            reference = int(spatial.argmax())
            heat = float(np.max(np.abs(delta))) or 1
            fig, ax = plt.subplots(2, 3, figsize=(10, 6.4))
            ax[0, 0].imshow(pixels.permute(1, 2, 0))
            row, col = divmod(reference, GRID)
            ax[0, 0].scatter((col+.5)*512/GRID-.5, (row+.5)*512/GRID-.5,
                             color='white', marker='+', s=150)
            for axis, matrix, title in [(ax[0, 1], low[reference], '256 affinity'),
                                         (ax[0, 2], hi[reference], '512 aligned affinity')]:
                axis.imshow(matrix.reshape(GRID, GRID), cmap='viridis', vmin=-1, vmax=1)
                axis.set_title(title)
            h = ax[1, 0].imshow(delta, cmap='coolwarm', vmin=-heat, vmax=heat)
            ax[1, 0].set_title('Gram difference (512 - 256)')
            fig.colorbar(h, ax=ax[1, 0], shrink=.75)
            h = ax[1, 1].imshow(spatial, cmap='magma', vmin=0)
            ax[1, 1].set_title('Mean squared difference per patch')
            fig.colorbar(h, ax=ax[1, 1], shrink=.75)
            ax[1, 2].text(.5, .5, f'Mean MSE\n{spatial.mean():.5g}\n\n'
                          'Affinity maps use the patch\nwith the largest MSE.',
                          ha='center', va='center', transform=ax[1, 2].transAxes)
            for axis in ax.flat:
                axis.set_axis_off()
            fig.suptitle(f"{rows[i]['generator']} | {rows[i]['label']} | {reason.strip()}")
            fig.tight_layout()
            fig.savefig(dest / f'{i:06d}.png', dpi=140)
            plt.close(fig)
            results.append((i, *image_key(rows[i]), scores[MAIN][i], spatial.mean(), reason.strip()))
    write_csv(dest / 'selection.csv', ('index', 'path', 'generator', 'label', 'saved_mse', 'rendered_mse', 'reason'), results)


def analyze(run, bundle, baselines, bootstrap_count, seed):
    config, rows, sizes, curves = bundle
    output = run / 'report'
    output.mkdir(exist_ok=True)
    labels, groups = groups_for(rows)
    if any(labels[idx].all() or not labels[idx].any() for idx in groups.values()):
        raise ValueError(f'{run}: need at least one Real and one Fake image per generator')
    scores = {name: value[:, -1] for name, value in curves.items()}
    scores.update(baselines)
    summary, macros = summaries(scores, labels, groups)
    write_csv(output / 'summary.csv', SUMMARY_FIELDS, summary)
    table = {(r[0], r[1]): r[7] for r in summary}
    write_csv(output / 'comparison.csv', ('method', *groups, 'macro_auroc', 'worst_auroc', 'delta_vs_rigid_style'),
              ((m, *(table[m, g] for g in groups), v[3], v[-1],
                v[3]-macros[RIGID][3] if RIGID in macros else '') for m,v in macros.items()))
    write_csv(output / 'scores.csv', (*MANIFEST_FIELDS, 'native_width', 'native_height', *scores),
              ((*[r[k] for k in MANIFEST_FIELDS], *sizes[i], *(v[i] for v in scores.values()))
               for i,r in enumerate(rows)))
    layer_stats = []
    for i, stage in enumerate(config['stages']):
        stats, _ = summaries({k: v[:, i] for k,v in curves.items()}, labels, groups)
        layer_stats.extend((stage, *row) for row in stats)
        if (i + 1) % 5 == 0 or stage == 'final_ln':
            print(f'{run.name}: analyzed {i + 1}/{len(config["stages"])} stages', flush=True)
    write_csv(output / 'by_block.csv', ('stage', *SUMMARY_FIELDS), layer_stats)
    native_analysis(output, labels, groups, sizes, {k:scores[k] for k in (MAIN, *baselines)}, seed)
    if bootstrap_count:
        print(f'{run.name}: paired bootstrap ({bootstrap_count:,} replicates)', flush=True)
        names = (MAIN, 'cross_resolution__patch_cosine', 'cross_resolution__cls_cosine', *baselines)
        write_csv(output / 'bootstrap.csv', ('method', 'statistic', 'ci95_low', 'ci95_high'),
                  bootstrap({k:scores[k] for k in names}, labels, groups, bootstrap_count, seed))
    plots(output, config['stages'], layer_stats, groups, scores, labels)
    (output / 'audit.json').write_text(json.dumps(dict(config=config, images=len(rows),
        generators=list(groups), bootstrap_replicates=bootstrap_count, bootstrap_seed=seed,
        score_direction='higher_is_fake', native_matching='within generator, quarter-octave width and height bins',
        macro_averaging='equal weight per generator with both labels'), indent=2), encoding='utf-8')
    print(f'{run.name}: {len(rows):,} images | main macro AUROC {macros[MAIN][3]:.4f} | {output}', flush=True)
    return scores


def paired_robustness(output, primary, secondary):
    config, rows, _, curves = primary
    index = {image_key(row): i for i,row in enumerate(rows)}
    result = []
    comparisons = []
    bars = []
    for run, (other, other_rows, _, other_curves) in secondary:
        if (other['backbone'], other['jpeg_quality']) == (config['backbone'], config['jpeg_quality']):
            raise ValueError(f'{run}: expected a distinct backbone or JPEG condition')
        selected = [(index[image_key(row)], j) for j,row in enumerate(other_rows) if image_key(row) in index]
        if not selected:
            raise ValueError(f'{run}: no matched images for the robustness comparison')
        i, j = np.array(selected).T
        labels, groups = groups_for([rows[k] for k in i])
        scores = (curves[MAIN][i, -1], other_curves[MAIN][j, -1])
        pair = []
        for cfg, values in zip((config, other), scores):
            quality = cfg['jpeg_quality']
            tag = f'{cfg["backbone"]}/' + (f'JPEG Q{quality}' if quality else 'original')
            stats, macros = summaries({MAIN: values}, labels, groups)
            if MAIN not in macros:
                raise ValueError(f'{run}: matched subset needs Real and Fake in at least one generator')
            comparisons.extend((run.name, len(i), tag, *s) for s in stats)
            pair.append(macros[MAIN][3])
        bars.append(pair)
        result.append(run.name)
    write_csv(output / 'robustness.csv', ('comparison_run', 'matched_images', 'condition', *SUMMARY_FIELDS), comparisons)
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, label in enumerate(('Main on matched subset', 'Robustness condition')):
        v = np.array(bars)[:, j]
        ax.bar(np.arange(len(result))+(j-.5)*.32, v, width=.32, label=label)
    ax.set(xticks=np.arange(len(result)), xticklabels=result, ylim=(0, 1), ylabel='Macro AUROC')
    ax.axhline(.5, color='grey', lw=1, ls='--')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'robustness.png', dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--compare-run', type=Path, action='append', default=[],
                        help='Repeat for JPEG and alternate backbone runs')
    parser.add_argument('--evolution-data', type=Path,
                        help='Existing ViT-L/512 Evolution data/ shards for the Gaussian CLS and pre-LN Gram baselines')
    parser.add_argument('--baseline', nargs=3, action='append', default=[], metavar=('NAME', 'CSV', 'SCORE_COLUMN'))
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--examples-per-group', type=int, default=0,
                        help='Render this many quantiles per generator and label plus RIGID disagreements')
    parser.add_argument('--device', default='cuda:0', help='Device for optional example rendering')
    args = parser.parse_args()
    if args.bootstrap < 0 or args.examples_per_group < 0:
        parser.error('Bootstrap and example counts must be nonnegative')
    try:
        primary = load_run(args.run)
        reserved = set(primary[-1])
        baselines = read_evolution(args.evolution_data, primary[1]) if args.evolution_data else {}
        for name, path, column in args.baseline:
            if name in reserved or name in baselines:
                raise ValueError(f'Duplicate score name {name!r}')
            baselines[name] = read_baseline(Path(path), column, primary[1])
        scores = analyze(args.run, primary, baselines, args.bootstrap, args.seed)
        if args.compare_run:
            # Keep only the final curves in memory for the paired comparison.
            secondaries = []
            for run in args.compare_run:
                bundle = load_run(run)
                analyze(run, bundle, {}, 0, args.seed)
                secondaries.append((run, (bundle[0], bundle[1], None, {MAIN: bundle[-1][MAIN][:, -1:].copy()})))
            paired_robustness(args.run / 'report', primary, secondaries)
        if args.examples_per_group:
            render_examples(args.run / 'report', primary[0], primary[1], scores,
                            args.examples_per_group, args.device)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
