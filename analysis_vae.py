"""Analyze the one- and two-pass GenImage VAE residual experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import spearmanr

from dataset import MANIFEST_FIELDS, read_image_manifest
from experiment_vae import (BASELINES, BINS, CONDITIONS, HIST_BINS, METHODS, METRICS,
                            FFDNET_CONDITIONS, FFDNET_METRICS)


RIGID = 'RIGID-style L/512'
MAIN = tuple(f'{m}__{s}' for m in METHODS for s in
             ('conditional_error', 'normalized_conditional_error', 'crossfit_normalized_conditional_error'))
FOCUS = ('clean_mse', 'negative_clean_mse', 'weak_mse', *MAIN, RIGID)
PROJECTIONS = ('1F__linear_projection', '2F__linear_projection')


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def load_run(run):
    data = run/'data'
    config = json.loads((data/'config.json').read_text(encoding='utf-8'))
    is_ffdnet = config.get('model_kind') == 'ffdnet'
    metrics = FFDNET_METRICS if is_ffdnet else METRICS
    conditions = FFDNET_CONDITIONS if is_ffdnet else CONDITIONS
    names = [*BASELINES, *(f'{m}__{s}' for m in METHODS for s in metrics)]
    if config['schema'] != 1 or config['score_names'] != names or config['conditions'] != list(conditions):
        raise ValueError('Unsupported reconstruction result schema')
    rows = read_image_manifest(data/'manifest.csv')
    n = len(rows)
    scores = np.empty((n, len(names)), np.float32)
    curves = np.empty((n, 2, 3, BINS, 3), np.float32)
    sizes = np.empty((n, 2), np.int32)
    joint = np.zeros((len(config['groups']), 2, HIST_BINS, HIST_BINS), np.int64)
    control_ids = np.array(config['control_indices'], dtype=int)
    control_scores = np.empty((len(control_ids), len(conditions), len(names)), np.float32)
    control_curves = np.empty((len(control_ids), len(conditions), 2, 3, BINS, 3), np.float32)
    seen, seen_controls = np.zeros(n, bool), np.zeros(len(control_ids), bool)
    for path in sorted(data.glob('shard_*.npz')):
        with np.load(path) as s:
            idx, cidx = s['indices'], s['control_indices']
            if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or
                    len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= n) or seen[idx].any()):
                raise ValueError(f'Invalid/duplicate indices in {path}')
            loc = np.searchsorted(control_ids, cidx)
            if (np.any(loc >= len(control_ids)) or len(np.unique(cidx)) != len(cidx) or
                    not np.array_equal(control_ids[loc], cidx) or not np.isin(cidx, idx).all() or
                    seen_controls[loc].any()):
                raise ValueError(f'Invalid control indices in {path}')
            for key in ('scores', 'curves', 'native_sizes', 'control_scores', 'control_curves', 'joint_hist'):
                if not np.isfinite(s[key]).all():
                    raise ValueError(f'Nonfinite {key} in {path}')
            scores[idx], curves[idx], sizes[idx] = s['scores'], s['curves'], s['native_sizes']
            control_scores[loc], control_curves[loc] = s['control_scores'], s['control_curves']
            np.add.at(joint, s['hist_groups'], s['joint_hist'])
            seen[idx], seen_controls[loc] = True, True
    if not seen.all() or not seen_controls.all():
        raise ValueError(f'Incomplete run: {seen.sum()}/{n} images, {seen_controls.sum()}/{len(control_ids)} controls')
    expected = config['size']**2
    if (not np.all(curves[..., 0].sum(-1) == expected)
            or not np.all(control_curves[..., 0].sum(-1) == expected)
            or np.any(sizes <= 0)):
        raise ValueError('Incorrect pixel counts or native sizes')
    for g, key in enumerate(config['groups']):
        count = sum((r['generator'], r['label']) == tuple(key) for r in rows)
        if not np.all(joint[g].sum((1, 2)) == count * expected * 3):
            raise ValueError('Joint histogram count mismatch')
    return config, rows, scores, curves, sizes, joint, control_ids, control_scores, control_curves


def key(row):
    return row['path'], row['generator'], row['label']


def rigid_baseline(path, rows):
    wanted = {key(r) for r in rows}
    values = {}
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if RIGID in reader.fieldnames:
            column = RIGID
        elif {'view', 'cls_cosine_change'}.issubset(reader.fieldnames):
            column = 'cls_cosine_change'
        else:
            raise ValueError(f'{path}: expected RIGID-style L/512 or rigid_noise CLS score')
        for row in reader:
            k = key(row)
            if k not in wanted or (column == 'cls_cosine_change' and row['view'] != 'rigid_noise'):
                continue
            if k in values:
                raise ValueError(f'Duplicate RIGID score at {k}')
            values[k] = float(row[column])
    if len(values) != len(rows) or not np.isfinite(list(values.values())).all():
        raise ValueError(f'{path}: {len(values):,}/{len(rows):,} finite RIGID records required')
    return np.array([values[key(r)] for r in rows])


def score_dict(config, values):
    result = {name: values[:, j] for j, name in enumerate(config['score_names'])}
    # VAE reconstruction similarity is a conventional fake-high baseline.
    for name in ('clean_mse', 'clean_l1', 'weak_mse', 'strong_mse'):
        result['negative_'+name] = -result[name]
    return result


def groups_and_labels(rows):
    gen = np.array([r['generator'] for r in rows])
    labels = np.array([r['label'] == 'fake' for r in rows])
    return labels, {g: np.flatnonzero(gen == g) for g in sorted(set(gen))}


def summarize(scores, labels, groups, indices=None):
    if indices is not None:
        mask = np.zeros(len(labels), bool)
        mask[indices] = True
        groups = {g: i[mask[i]] for g, i in groups.items()}
    stats = []
    for name, value in scores.items():
        local = []
        for gen, idx in groups.items():
            y = labels[idx]
            if not y.any() or y.all():
                continue
            v = value[idx]
            fpr, tpr, _ = roc_curve(y, v)
            auc = roc_auc_score(y, v)
            real_mean, fake_mean = v[~y].mean(), v[y].mean()
            row = (name, gen, int((~y).sum()), int(y.sum()), real_mean, fake_mean, fake_mean-real_mean,
                   auc, tpr[fpr <= .01].max(), tpr[fpr <= .05].max(), auc)
            local.append(row)
        if local:
            stats.extend(local)
            avg = np.array([r[4:10] for r in local]).mean(0)
            stats.append((name, 'macro', sum(r[2] for r in local), sum(r[3] for r in local),
                          *avg, min(r[7] for r in local)))
    return stats


SUMMARY_FIELDS = ('method', 'generator', 'n_real', 'n_fake', 'real_mean', 'fake_mean',
                  'fake_minus_real', 'auroc_fake_high', 'tpr_at_1pct_fpr', 'tpr_at_5pct_fpr', 'worst_auroc')


def comparison_table(output, stats, groups):
    auc = {(r[0], r[1]): r[7] for r in stats}
    macro = {r[0]: r for r in stats if r[1] == 'macro'}
    reference = macro.get(RIGID)
    write_csv(output/'comparison.csv', ('method', *groups, 'macro_auroc', 'worst_auroc', 'delta_vs_rigid'),
              ((m, *(auc.get((m, g), '') for g in groups), r[7], r[-1],
                r[7]-reference[7] if reference else '') for m,r in macro.items()))
    return macro


def match_bins(bins, labels, groups, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for idx in groups.values():
        _, inv = np.unique(bins[idx], axis=0, return_inverse=True)
        for k in np.unique(inv):
            group = idx[inv == k]
            r, f = group[~labels[group]], group[labels[group]]
            n = min(len(r), len(f))
            selected.extend(rng.choice(r, n, replace=False))
            selected.extend(rng.choice(f, n, replace=False))
    return np.array(selected, dtype=int)


def native_matching(sizes, labels, groups, seed):
    return match_bins(np.floor(4*np.log2(sizes)).astype(int), labels, groups, seed)


def statistic_matching(scores, labels, groups, names, seed):
    # Within each generator, balance classes jointly over pooled quintiles.
    bins = np.empty((len(labels), len(names)), dtype=int)
    for idx in groups.values():
        for j, name in enumerate(names):
            x = scores[name][idx]
            edges = np.quantile(x, [.2, .4, .6, .8])
            bins[idx, j] = np.searchsorted(edges, x, side='right')
    return match_bins(bins, labels, groups, seed)


def curve_stats(curves, indices):
    # Macro over images, using per-image per-channel quantile bins.
    counts = curves[indices, ..., 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        e = np.divide(curves[indices, ..., 1], counts, out=np.zeros_like(counts), where=counts>0)
        v = np.divide(curves[indices, ..., 2], counts, out=np.zeros_like(counts), where=counts>0)
    valid = (counts>0).sum(0)
    return (np.divide(e.sum(0, dtype=np.float64), valid, out=np.zeros_like(valid, dtype=float), where=valid>0),
            np.divide(v.sum(0, dtype=np.float64), valid, out=np.zeros_like(valid, dtype=float), where=valid>0), valid)


def curve_report(output, curves, labels, groups, tag='main', plot=True):
    records = []
    profiles = {}
    for gen, idx in {'all_images':np.arange(len(labels)), **groups}.items():
        for fake, label in ((False, 'real'), (True, 'fake')):
            selected = idx[labels[idx] == fake]
            if not len(selected):
                continue
            e, v, valid = curve_stats(curves, selected)
            profiles[gen,label] = (e, v, valid)
            for m, method in enumerate(METHODS):
                for c, channel in enumerate('RGB'):
                    for k in range(BINS):
                        records.append((tag, gen, label, method, channel, k+1, len(selected),
                                        valid[m,c,k], v[m,c,k], e[m,c,k]))
    if plot:
        # Per-image quantiles and corresponding physical mean V.
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for m, method in enumerate(METHODS):
            for label in ('real', 'fake'):
                e, v, valid = profiles['all_images', label]
                y = np.where(valid[m]>0,e[m],np.nan).mean(0)
                x = np.where(valid[m]>0,v[m],np.nan).mean(0)
                axes[m,0].plot(np.arange(1,BINS+1), y, 'o-', ms=3, label=label)
                axes[m,1].plot(x, y, 'o-', ms=3, label=label)
            for a in axes[m]:
                a.axhline(0, color='grey', ls='--', lw=1)
                a.set_ylabel(f'{method} mean error')
                a.legend()
                a.grid(alpha=.2)
            axes[m,0].set_xlabel('Within-image condition quantile')
            axes[m,1].set_xlabel('Mean condition value [pixel scale]')
        fig.tight_layout()
        fig.savefig(output/f'conditional_curves_{tag}.png', dpi=150)
        plt.close(fig)
        fig, axes = plt.subplots(len(METHODS),len(groups), figsize=(3*len(groups),6), squeeze=False)
        for m, method in enumerate(METHODS):
            for j,g in enumerate(groups):
                a = axes[m,j]
                for label in ('real','fake'):
                    e,_,valid = profiles[g,label]
                    a.plot(np.arange(1,BINS+1), np.where(valid[m]>0,e[m],np.nan).mean(0), label=label)
                a.axhline(0, color='grey', ls='--', lw=.8)
                a.set_title(f'{g} / {method}')
                a.set_xlabel('Quantile')
                if j == 0:
                    a.set_ylabel('Mean error')
                    a.legend()
        fig.tight_layout()
        fig.savefig(output/f'conditional_curves_by_generator_{tag}.png',dpi=135)
        plt.close(fig)
    return records


def save_plots(output, config, scores, labels, groups, macro, joint):
    methods = [m for m in (*FOCUS, *PROJECTIONS) if m in scores]
    figure, axis = plt.subplots(figsize=(10, max(5, len(methods)*.42)))
    axis.barh(methods, [macro[m][7] for m in methods])
    axis.invert_yaxis()
    axis.set(xlim=(0,1), xlabel='Macro AUROC (higher score = fake)')
    axis.axvline(.5,color='grey',ls='--')
    if RIGID in macro:
        axis.axvline(macro[RIGID][7],color='tab:red',ls=':',label=RIGID)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output/'auroc_macro.png',dpi=155)
    plt.close(figure)
    indices = {(g, l):i for i,(g,l) in enumerate(config['groups'])}
    fig, axes = plt.subplots(2,2,figsize=(9,8))
    limit = config['hist_limit']
    for m,method in enumerate(METHODS):
        for j,label in enumerate(('real','fake')):
            h = sum(joint[indices[g,label],m] for g in groups)
            image = np.log10(h/h.sum()+1e-10)
            p = axes[m,j].imshow(image,origin='lower',extent=(-limit,limit,-limit,limit),
                                 aspect='auto',vmin=-7,vmax=-1,cmap='viridis')
            axes[m,j].set(title=f'{method} / {label}',xlabel='Condition',ylabel='Error')
            fig.colorbar(p,ax=axes[m,j],label='log10 probability')
    fig.tight_layout()
    fig.savefig(output/'joint_distribution.png',dpi=155)
    plt.close(fig)
    np.savez_compressed(output/'joint_histograms.npz', counts=joint,
                        groups=np.array(config['groups']), methods=np.array(METHODS),
                        edges=np.linspace(-limit,limit,HIST_BINS+1))
    distributions = [m for m in (*MAIN, *PROJECTIONS) if m in scores]
    columns = (len(distributions)+1)//2
    fig,axes = plt.subplots(2,columns,figsize=(4*columns,7))
    for ax,name in zip(axes.flat,distributions):
        values = scores[name]
        bins = np.linspace(*np.quantile(values,[.005,.995]),65)
        if bins[-1] == bins[0]:
            bins = np.linspace(bins[0]-1e-6,bins[0]+1e-6,65)
        for fake,label in ((False,'real'),(True,'fake')):
            ax.hist(values[labels==fake],bins=bins,density=True,histtype='step',label=label)
        ax.set_title(name.replace('__',' / ').replace('_',' '),fontsize=9)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output/'score_distributions.png',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6))
    for method in ('negative_clean_mse', '1F__normalized_conditional_error', '2F__normalized_conditional_error',
                   *PROJECTIONS, RIGID):
        if method not in scores:
            continue
        fpr_grid=np.linspace(0,1,501)
        traces=[]
        for idx in groups.values():
            y=labels[idx]
            if y.any() and not y.all():
                fpr,tpr,_=roc_curve(y,scores[method][idx])
                traces.append(np.interp(fpr_grid,fpr,tpr))
        ax.plot(fpr_grid,np.mean(traces,axis=0),label=f'{method} ({macro[method][7]:.3f})')
    ax.plot([0,1],[0,1],'--',color='grey')
    ax.set(xlabel='FPR',ylabel='TPR',title='Macro ROC')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'roc.png',dpi=150)
    plt.close(fig)


def control_report(output, config, rows, main, curves, control_ids, control_scores, control_curves):
    if not len(control_ids):
        return
    control_rows = [rows[i] for i in control_ids]
    labels, groups = groups_and_labels(control_rows)
    selected = {name:values[control_ids] for name,values in main.items() if name != RIGID}
    main_stats = summarize(selected, labels, groups)
    reference = {(r[0],r[1]):r[7] for r in main_stats}
    all_stats = [('main_matched',*row,0.) for row in main_stats]
    shifts, repeat = [], []
    curves_out = curve_report(output,curves[control_ids],labels,groups,'main_matched',False)
    conditions = config['conditions']
    for j,condition in enumerate(conditions):
        altered = score_dict(config,control_scores[:,j])
        stats = summarize(altered,labels,groups)
        all_stats.extend((condition,*r,r[7]-reference[r[0],r[1]]) for r in stats)
        curves_out.extend(curve_report(output,control_curves[:,j],labels,groups,condition,False))
        for method in altered:
            for g,idx in groups.items():
                for fake,label in ((False,'real'),(True,'fake')):
                    take = idx[labels[idx]==fake]
                    if len(take):
                        d=altered[method][take]-selected[method][take]
                        shifts.append((condition,method,g,label,len(take),float(d.mean()),float(np.median(d))))
                        if condition=='repeat_noise':
                            a,b=selected[method][take],altered[method][take]
                            corr=spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
                            repeat.append((method,g,label,len(take),corr,float(np.abs(d).mean())))
    write_csv(output/'control_auroc.csv',('condition',*SUMMARY_FIELDS,'delta_vs_matched_main'),all_stats)
    write_csv(output/'control_paired_shifts.csv',('condition','method','generator','label','n','mean_delta','median_delta'),shifts)
    write_csv(output/'noise_repeatability.csv',('method','generator','label','n','spearman','mean_absolute_change'),repeat)
    write_csv(output/'control_curves.csv',CURVE_FIELDS,curves_out)
    methods = [m for m in ('1F__normalized_conditional_error','2F__normalized_conditional_error',
                           *PROJECTIONS) if m in selected]
    fig,axes=plt.subplots(1,len(methods),figsize=(6.5*len(methods),5))
    for a,method in zip(axes,methods):
        cond=['main_matched',*conditions]
        auc={(r[0],r[1]):r[8] for r in all_stats if r[2]=='macro'}
        a.bar(range(len(cond)),[auc[c,method] for c in cond])
        a.set(xticks=range(len(cond)),xticklabels=cond,ylim=(0,1),title=method,ylabel='Macro AUROC')
        a.tick_params(axis='x',rotation=35)
        a.axhline(.5,color='grey',ls='--')
    fig.tight_layout()
    fig.savefig(output/'controls.png',dpi=150)
    plt.close(fig)


CURVE_FIELDS = ('condition','generator','label','method','channel','quantile_bin','n_images',
                'nonempty_images','mean_condition','mean_error')


def render_examples(run, output, rows, config):
    dest = output/'examples'
    dest.mkdir(exist_ok=True)
    records=[]
    for i in config['example_indices']:
        path=run/'data'/'examples'/f'{i:06d}.npz'
        with np.load(path) as archive:
            x,clean,ys,yt,weak,strong=archive['views'].astype(np.float32)
        e,r,u=x-weak,ys-weak,weak-strong
        signed=[e,r,u,e*r,e*u]
        fig,axes=plt.subplots(2,6,figsize=(16,6))
        for ax,im,title in zip(axes[0],(x,clean,ys,yt,weak,strong),
                               ('Original','Clean reconstruction','Weak noise','Strong noise','Weak reconstruction','Strong reconstruction')):
            ax.imshow(im.transpose(1,2,0).clip(0,1))
            ax.set_title(title,fontsize=9)
            ax.axis('off')
        for ax,im,title in zip(axes[1],signed,('Error E','Removed R','Update U','E × R','E × U')):
            # Channel average signed maps; scales set per map for visibility.
            image=im.mean(0)
            limit=max(np.quantile(np.abs(image),.99),1e-7)
            p=ax.imshow(image,cmap='coolwarm',vmin=-limit,vmax=limit)
            ax.set_title(title)
            ax.axis('off')
            fig.colorbar(p,ax=ax,shrink=.65)
        axes[1,-1].axis('off')
        fig.suptitle(f"{rows[i]['generator']} | {rows[i]['label']} | index {i}")
        fig.tight_layout()
        filename=f'{i:06d}.png'
        fig.savefig(dest/filename,dpi=120)
        plt.close(fig)
        records.append((i,*[rows[i][k] for k in MANIFEST_FIELDS],filename))
    write_csv(dest/'selection.csv',('index',*MANIFEST_FIELDS,'plot'),records)


def main(*, model_kind='vae'):
    parser=argparse.ArgumentParser(description=f'Analyze the GenImage {model_kind.upper()} residual experiment')
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--rigid-scores',type=Path,help='Existing gram_vitl_512/scores.csv or cr_full/report/scores.csv')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    config,rows,values,curves,sizes,joint,cids,cvalues,ccurves=load_run(args.run)
    if config.get('model_kind', 'vae') != model_kind:
        parser.error(f'This command expects a {model_kind} experiment')
    labels,groups=groups_and_labels(rows)
    if any(labels[idx].all() or not labels[idx].any() for idx in groups.values()):
        raise ValueError('Each generator must have both classes')
    scores=score_dict(config,values)
    path=args.rigid_scores
    if path is None:
        candidates=[Path(root)/'gram_vitl_512'/'scores.csv' for root in ('results','gram_results')]
        path=next((p for p in candidates if p.is_file()),None)
        if path is not None:
            try:
                scores[RIGID]=rigid_baseline(path,rows)
            except ValueError as exc:
                print(f'Optional RIGID comparison skipped: {exc}',flush=True)
                path=None
    else:
        scores[RIGID]=rigid_baseline(path,rows)
    output=args.run/'report'
    output.mkdir(exist_ok=True)
    print(f'Analyzing {len(rows):,} images and {len(cids):,} matched controls...',flush=True)
    stats=summarize(scores,labels,groups)
    write_csv(output/'summary.csv',SUMMARY_FIELDS,stats)
    macro=comparison_table(output,stats,groups)
    write_csv(output/'scores.csv',(*MANIFEST_FIELDS,'native_width','native_height','discovery',*scores),
              ((*[row[k] for k in MANIFEST_FIELDS],*sizes[i],int(discovery),*(a[i] for a in scores.values()))
               for i,(row,discovery) in enumerate(zip(rows,np.isin(np.arange(len(rows)),config['pilot_indices'])))))
    pilot=np.array(config['pilot_indices'],dtype=int)
    held=np.setdiff1d(np.arange(len(rows)),pilot)
    if pilot.size and held.size:
        discovery=summarize(scores,labels,groups,pilot)
        direction={r[0]:(1 if r[7]>=.5 else -1) for r in discovery if r[1]=='macro'}
        oriented={m:direction[m]*v for m,v in scores.items() if m in direction}
        fixed=summarize(scores,labels,groups,held)
        oriented_stats=summarize(oriented,labels,groups,held)
        write_csv(output/'discovery_heldout.csv',('subset','direction_multiplier',*SUMMARY_FIELDS),
                  [('discovery_raw',1,*r) for r in discovery]+[('heldout_raw',1,*r) for r in fixed]+
                  [('heldout_discovery_direction',direction[r[0]],*r) for r in oriented_stats])
        if model_kind == 'ffdnet':
            auc = {(r[0], r[1]): r[7] for r in oriented_stats}
            write_csv(output/'heldout_comparison.csv', ('method', 'direction_multiplier', *groups,
                      'macro_auroc', 'worst_auroc'),
                      ((r[0], direction[r[0]], *(auc.get((r[0], g), '') for g in groups), r[7], r[-1])
                       for r in oriented_stats if r[1] == 'macro'))
    matched=native_matching(sizes,labels,groups,args.seed)
    write_csv(output/'native_size_matched.csv',SUMMARY_FIELDS,summarize(scores,labels,groups,matched))
    matched_stats = []
    for tag, names in (
            ('variance_and_frequency', ('input_variance', 'high_frequency_energy')),
            ('mse_and_frequency', ('weak_mse', 'high_frequency_energy'))):
        ids = statistic_matching(scores, labels, groups, names, args.seed)
        matched_stats.extend((tag, *r) for r in summarize(scores,labels,groups,ids))
    write_csv(output/'statistic_matched_auroc.csv',('matched_variables',*SUMMARY_FIELDS),matched_stats)
    write_csv(output/'native_sizes.csv',('generator','label','width','height','n'),
              ((g,label,*sz,int(n)) for g,idx in groups.items() for label,fake in [('real',False),('fake',True)]
               for sz,n in zip(*np.unique(sizes[idx[labels[idx]==fake]],axis=0,return_counts=True))))
    write_csv(output/'conditional_curves.csv',CURVE_FIELDS,curve_report(output,curves,labels,groups))
    save_plots(output,config,scores,labels,groups,macro,joint)
    print('Analyzing paired controls and representative maps...',flush=True)
    control_report(output,config,rows,scores,curves,cids,cvalues,ccurves)
    render_examples(args.run,output,rows,config)
    (output/'audit.json').write_text(json.dumps(dict(images=len(rows),controls=len(cids),generators=list(groups),
        discovery_images=len(pilot),heldout_images=len(held),native_matched_images=len(matched),
        rigid_scores=str(path) if path else None,config=config,
        main_score_direction='higher is fake, signed; explicit negative reconstruction baselines are also reported',
        discovery_direction='one sign per method chosen using discovery macro only',
        curves='image-weighted, per-channel quantile bins; absent bins excluded',
        joint_histogram='pixel counts; edge bins include overflow',
        interpretation=('FFDNet conditions on Gaussian noise sigma and was trained for denoising; '
                        'conditional-mean optimality is an empirical assumption'
                        if model_kind == 'ffdnet' else
                        'Stable Diffusion VAE is not an ideal noise-conditioned MMSE estimator')),indent=2),encoding='utf-8')
    print('Method                                      Macro AUROC',flush=True)
    for name in (*FOCUS, *PROJECTIONS):
        if name in macro:
            print(f'{name:43s} {macro[name][7]:.4f}',flush=True)
    print(f'Report: {output}',flush=True)


if __name__=='__main__':
    main()
