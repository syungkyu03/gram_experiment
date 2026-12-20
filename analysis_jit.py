"""Analyze a complete JiT run and compare B/32 and L/32 on matching images."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve

from dataset import MANIFEST_FIELDS, read_image_manifest
from analysis_vae import (RIGID, SUMMARY_FIELDS, comparison_table, curve_stats,
                          groups_and_labels, native_matching, rigid_baseline,
                          statistic_matching, summarize, write_csv)
from experiment_jit import (LEVELS, PAIRS, METHODS, METRICS, SCORE_NAMES, CONDITIONS,
                            BINS, HIST_BINS)


FOCUS = ('linear', 'conditional_error', 'normalized_conditional_error',
         'crossfit_conditional_error', 'conditional_excess', 'linear_projection')
CURVE_FIELDS = ('condition','generator','label','method','channel','quantile_bin',
                'n_images','nonempty_images','mean_condition','mean_error')


def load_run(run):
    data = run/'data'
    config = json.loads((data/'config.json').read_text(encoding='utf-8'))
    conditions = tuple(config['conditions'])
    if (config['schema'] != 1 or config.get('model_kind') != 'jit'
            or config['levels'] != list(LEVELS) or config['pairs'] != [list(p) for p in PAIRS]
            or config['methods'] != list(METHODS) or config['score_names'] != list(SCORE_NAMES)
            or conditions not in (CONDITIONS, CONDITIONS[:-1])):
        raise ValueError(f'Invalid JiT result schema at {data}')
    rows = read_image_manifest(data/'manifest.csv')
    n, m, c, s = len(rows),len(METHODS),len(conditions),len(SCORE_NAMES)
    ids = np.array(config['control_indices'],dtype=int)
    values = np.empty((n,s),np.float32)
    curves = np.empty((n,m,3,BINS,3),np.float32)
    sizes = np.empty((n,2),np.int32)
    joint = np.zeros((len(config['groups']),m,HIST_BINS,HIST_BINS),np.int64)
    controls = np.empty((len(ids),c,s),np.float32)
    control_curves = np.empty((len(ids),c,m,3,BINS,3),np.float32)
    seen, seen_controls = np.zeros(n,bool),np.zeros(len(ids),bool)
    for path in sorted(data.glob('shard_*.npz')):
        with np.load(path) as shard:
            idx, cidx = shard['indices'],shard['control_indices']
            if (idx.ndim!=1 or not np.issubdtype(idx.dtype,np.integer) or np.any(idx<0)
                    or np.any(idx>=n) or len(np.unique(idx))!=len(idx) or seen[idx].any()):
                raise ValueError(f'Invalid indices in {path}')
            loc = np.searchsorted(ids,cidx)
            if (np.any(loc>=len(ids)) or len(np.unique(cidx))!=len(cidx)
                    or not np.array_equal(ids[loc],cidx) or not np.isin(cidx,idx).all()
                    or seen_controls[loc].any()):
                raise ValueError(f'Invalid control indices in {path}')
            arrays = {k:shard[k] for k in ('scores','curves','native_sizes','joint_hist','hist_groups',
                                         'control_scores','control_curves')}
            for key,array in arrays.items():
                if not np.isfinite(array).all():
                    raise ValueError(f'Nonfinite {key} in {path}')
            if (arrays['scores'].shape!=(len(idx),s) or arrays['curves'].shape!=(len(idx),m,3,BINS,3)
                    or arrays['control_scores'].shape!=(len(cidx),c,s)
                    or arrays['control_curves'].shape!=(len(cidx),c,m,3,BINS,3)):
                raise ValueError(f'Unexpected array shape in {path}')
            values[idx],curves[idx],sizes[idx] = arrays['scores'],arrays['curves'],arrays['native_sizes']
            controls[loc],control_curves[loc] = arrays['control_scores'],arrays['control_curves']
            np.add.at(joint,arrays['hist_groups'],arrays['joint_hist'])
            seen[idx],seen_controls[loc] = True,True
    if not seen.all() or not seen_controls.all():
        raise ValueError(f'Incomplete run: {seen.sum():,}/{n:,} images, {seen_controls.sum():,}/{len(ids):,} controls')
    expected = config['size']**2
    if (np.any(sizes<=0) or not np.all(curves[...,0].sum(-1)==expected)
            or not np.all(control_curves[...,0].sum(-1)==expected)):
        raise ValueError('Incorrect pixel counts or image sizes')
    for j,group in enumerate(config['groups']):
        count = sum([r['generator'],r['label']]==group for r in rows)
        if not np.all(joint[j].sum((1,2))==count*expected*3):
            raise ValueError(f'Incorrect joint histogram for {group}')
    return config,rows,values,curves,sizes,joint,ids,controls,control_curves


def score_dict(values):
    result = {name:values[:,j] for j,name in enumerate(SCORE_NAMES)}
    for name in ('clean_mse','clean_l1',*(f'1F_{n}__mse' for n in LEVELS)):
        result['negative_'+name] = -result[name]
    return result


def load_previous_scores(path, rows, label):
    wanted = {(r['path'],r['generator'],r['label']):i for i,r in enumerate(rows)}
    source_names = ('clean_mse','weak_mse','2F__conditional_error','2F__normalized_conditional_error',
                    '2F__conditional_excess','2F__linear_projection','2F__linear')
    output = {f'{label}__{name}':np.full(len(rows),np.nan) for name in source_names}
    seen = set()
    with path.open(newline='',encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        required = {'path','generator','label','2F__linear','2F__energy'}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f'Missing required columns at {path}')
        for r in reader:
            k = (r['path'],r['generator'],r['label'])
            if k not in wanted:
                continue
            if k in seen:
                raise ValueError(f'Duplicate previous score: {k}')
            seen.add(k)
            for name in source_names:
                if name=='2F__linear_projection':
                    value = float(r['2F__linear'])**2/max(float(r['2F__energy']),1e-20)
                else:
                    value = float(r[name])
                output[f'{label}__{name}'][wanted[k]] = value
    if len(seen)!=len(rows) or not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError(f'Previous scores {path}: {len(seen)}/{len(rows)} images matched')
    return output


def direction_report(output, scores, labels, groups, pilot):
    indices = np.arange(len(labels))
    held = np.setdiff1d(indices,pilot)
    if len(pilot) and len(held):
        discovery = summarize(scores,labels,groups,pilot)
        directions = {r[0]:1 if r[7]>=.5 else -1 for r in discovery if r[1]=='macro'}
        if len(directions)!=len(scores):
            raise ValueError('Discovery subset requires both labels')
        oriented = {name:directions[name]*v for name,v in scores.items()}
        raw = summarize(scores,labels,groups,held)
        stats = summarize(oriented,labels,groups,held)
        write_csv(output/'discovery_heldout.csv',('subset','direction_multiplier',*SUMMARY_FIELDS),
                  [('discovery_raw',1,*r) for r in discovery]+[('heldout_raw',1,*r) for r in raw]+
                  [('heldout_discovery_direction',directions[r[0]],*r) for r in stats])
        lookup = {(r[0],r[1]):r[7] for r in stats}
        write_csv(output/'heldout_comparison.csv',
                  ('method','direction_multiplier',*groups,'macro_auroc','worst_auroc'),
                  ((r[0],directions[r[0]],*(lookup.get((r[0],g),'') for g in groups),r[7],r[-1])
                   for r in stats if r[1]=='macro'))
        return directions,oriented,held,stats
    # A small smoke test may have no held-out images. Keep raw direction.
    return dict.fromkeys(scores,1),scores,indices,summarize(scores,labels,groups)


def curve_report(output, curves, labels, groups, condition, render=False):
    records, profiles = [],{}
    for gen,idx in {'all_images':np.arange(len(labels)),**groups}.items():
        for fake,label in ((False,'real'),(True,'fake')):
            take = idx[labels[idx]==fake]
            if not len(take):
                continue
            e,v,valid = curve_stats(curves,take)
            profiles[gen,label] = (e,v,valid)
            records.extend((condition,gen,label,method,channel,k+1,len(take),valid[j,c,k],v[j,c,k],e[j,c,k])
                           for j,method in enumerate(METHODS) for c,channel in enumerate('RGB')
                           for k in range(BINS))
    if render:
        for use_quantile in (True,False):
            fig,axes = plt.subplots(2,4,figsize=(16,7))
            for j,(method,ax) in enumerate(zip(METHODS,axes.flat)):
                for label in ('real','fake'):
                    e,v,valid = profiles['all_images',label]
                    y = np.where(valid[j]>0,e[j],np.nan).mean(0)
                    x = np.arange(1,BINS+1) if use_quantile else np.where(valid[j]>0,v[j],np.nan).mean(0)
                    ax.plot(x,y,'o-',ms=3,label=label)
                ax.axhline(0,color='grey',ls='--',lw=.8)
                ax.set(title=method,xlabel='Quantile' if use_quantile else 'Mean condition value',
                       ylabel='Mean error')
                ax.grid(alpha=.2)
                ax.legend()
            fig.tight_layout()
            fig.savefig(output/f'conditional_curves_{"quantile" if use_quantile else "physical"}.png',dpi=145)
            plt.close(fig)
        for j,method in enumerate(METHODS):
            fig,axes = plt.subplots(2,(len(groups)+1)//2,figsize=(3.4*((len(groups)+1)//2),6),squeeze=False)
            for gen,ax in zip(groups,axes.flat):
                for label in ('real','fake'):
                    e,_,valid=profiles[gen,label]
                    ax.plot(np.arange(1,BINS+1),np.where(valid[j]>0,e[j],np.nan).mean(0),label=label)
                ax.axhline(0,color='grey',ls='--',lw=.8)
                ax.set(title=gen,xlabel='Quantile',ylabel='Mean error')
                ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(groups):]:
                ax.axis('off')
            fig.tight_layout()
            fig.savefig(output/f'curves_by_generator_{method}.png',dpi=135)
            plt.close(fig)
    return records


def save_plots(output,config,scores,labels,groups,ids,stats,joint):
    macro = {r[0]:r[7] for r in stats if r[1]=='macro'}
    metrics = ('linear_projection','conditional_error','normalized_conditional_error','linear')
    fig,ax = plt.subplots(figsize=(12,5))
    xx = np.arange(len(METHODS))
    for j,metric in enumerate(metrics):
        ax.bar(xx+(j-1.5)*.2,[macro[f'{m}__{metric}'] for m in METHODS],width=.2,label=metric)
    ax.axhline(.5,c='grey',ls='--')
    if RIGID in macro:
        ax.axhline(macro[RIGID],c='tab:red',ls=':',label=RIGID)
    ax.set(xticks=xx,xticklabels=METHODS,ylim=(0,1),ylabel='Macro AUROC (fixed direction)')
    ax.tick_params(axis='x',rotation=25)
    ax.legend(fontsize=8,ncol=3)
    fig.tight_layout()
    fig.savefig(output/'auroc_macro.png',dpi=155)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(8,6))
    methods = ('negative_clean_mse',RIGID,*(f'2F_{a}_{b}__linear_projection' for a,b in PAIRS),
               '2F_75_150__conditional_error')
    for method in methods:
        if method not in scores:
            continue
        fpr_grid = np.linspace(0,1,501)
        traces = []
        for group in groups.values():
            idx = np.intersect1d(ids,group)
            y = labels[idx]
            if y.any() and not y.all():
                fpr,tpr,_ = roc_curve(y,scores[method][idx])
                traces.append(np.interp(fpr_grid,fpr,tpr))
        if traces:
            ax.plot(fpr_grid,np.mean(traces,axis=0),label=f'{method} ({macro[method]:.3f})')
    ax.plot([0,1],[0,1],'--',c='grey')
    ax.set(xlabel='FPR',ylabel='TPR',title='Macro ROC')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'roc.png',dpi=150)
    plt.close(fig)

    for metric in ('linear_projection','conditional_error','normalized_conditional_error'):
        fig,axes = plt.subplots(2,4,figsize=(16,7))
        for method,ax in zip(METHODS,axes.flat):
            v = scores[f'{method}__{metric}'][ids]
            lo,hi = np.quantile(v,[.005,.995])
            if lo==hi:
                lo,hi=lo-1e-6,hi+1e-6
            bins=np.linspace(lo,hi,65)
            for fake,label in ((False,'real'),(True,'fake')):
                # Include the displayed tails in the edge bins, even for
                # tiny splits or perfectly separated score distributions.
                ax.hist(np.clip(v[labels[ids]==fake],lo,hi),bins=bins,density=True,
                        histtype='step',label=label)
            ax.set_title(method)
            ax.legend()
        fig.tight_layout()
        fig.savefig(output/f'distributions_{metric}.png',dpi=140)
        plt.close(fig)

    positions = {(g,l):i for i,(g,l) in enumerate(config['groups'])}
    limits = np.array(config['hist_limits'])
    for start in (0,4):
        fig,axes = plt.subplots(4,2,figsize=(9,15))
        for row,j in enumerate(range(start,min(start+4,len(METHODS)))):
            e_limit, v_limit = limits[j]
            for column,label in enumerate(('real','fake')):
                h = sum(joint[positions[g,label],j] for g in groups)
                img = np.log10(h/h.sum()+1e-10)
                p = axes[row,column].imshow(img,origin='lower',extent=(-v_limit,v_limit,-e_limit,e_limit),
                                             aspect='auto',vmin=-7,vmax=-1,cmap='viridis')
                axes[row,column].set(title=f'{METHODS[j]} / {label}',xlabel='Condition',ylabel='Error')
                fig.colorbar(p,ax=axes[row,column],label='log10 probability')
        fig.tight_layout()
        fig.savefig(output/f'joint_distribution_{start//4+1}.png',dpi=140)
        plt.close(fig)
    edges = limits[:,:,None]*np.linspace(-1,1,HIST_BINS+1)
    np.savez_compressed(output/'joint_histograms.npz',counts=joint,groups=np.array(config['groups']),
                       methods=np.array(METHODS),error_edges=edges[:,0],condition_edges=edges[:,1])


def control_report(output, config, rows, main, curves, ids, values, conditional, directions):
    if not len(ids):
        return
    labels,groups = groups_and_labels([rows[i] for i in ids])
    # External baselines lack paired control runs.
    selected = {name:main[name][ids] for name in score_dict(values[:,0])}
    raw_ref = summarize(selected,labels,groups)
    oriented_ref = summarize({k:directions[k]*v for k,v in selected.items()},labels,groups)
    ref = {(r[0],r[1]):r[7] for r in raw_ref}
    oriented_auc = {(r[0],r[1]):r[7] for r in oriented_ref}
    raw_stats = [('main_matched',*r,0.) for r in raw_ref]
    fixed_stats = [('main_matched',directions[r[0]],*r,0.) for r in oriented_ref]
    shifts,repeat = [],[]
    all_curves = curve_report(output,curves[ids],labels,groups,'main_matched')
    for j,condition in enumerate(config['conditions']):
        changed = score_dict(values[:,j])
        raw_stats.extend((condition,*r,r[7]-ref[r[0],r[1]]) for r in summarize(changed,labels,groups))
        stats = summarize({k:directions[k]*v for k,v in changed.items()},labels,groups)
        fixed_stats.extend((condition,directions[r[0]],*r,r[7]-oriented_auc[r[0],r[1]]) for r in stats)
        all_curves.extend(curve_report(output,conditional[:,j],labels,groups,condition))
        for name,score in changed.items():
            for gen,idx in groups.items():
                for fake,label in ((False,'real'),(True,'fake')):
                    take=idx[labels[idx]==fake]
                    if not len(take):
                        continue
                    a,b=selected[name][take],score[take]
                    delta=b-a
                    shifts.append((condition,name,gen,label,len(take),delta.mean(),np.median(delta)))
                    if condition=='repeat_noise':
                        rho=spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
                        repeat.append((name,gen,label,len(take),rho,np.abs(delta).mean()))
    write_csv(output/'control_auroc.csv',('condition',*SUMMARY_FIELDS,'delta_vs_matched_main'),raw_stats)
    write_csv(output/'control_auroc_fixed_direction.csv',('condition','direction_multiplier',*SUMMARY_FIELDS,
              'delta_vs_matched_main'),fixed_stats)
    write_csv(output/'control_paired_shifts.csv',('condition','method','generator','label','n','mean_delta','median_delta'),shifts)
    write_csv(output/'noise_repeatability.csv',('method','generator','label','n','spearman','mean_absolute_change'),repeat)
    write_csv(output/'control_curves.csv',CURVE_FIELDS,all_curves)
    lookup={(r[0],r[2]):r[9] for r in fixed_stats if r[3]=='macro'}
    conditions=['main_matched',*config['conditions']]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,(a,b,metric) in zip(axes.flat,((a,b,metric) for metric in ('conditional_error','linear_projection') for a,b in PAIRS)):
        method=f'2F_{a}_{b}__{metric}'
        ax.barh(conditions,[lookup[c,method] for c in conditions])
        ax.invert_yaxis()
        ax.set(xlim=(0,1),title=method,xlabel='Macro AUROC')
        ax.axvline(.5,c='grey',ls='--')
    fig.tight_layout()
    fig.savefig(output/'controls.png',dpi=150)
    plt.close(fig)


def render_examples(run,output,rows,config):
    dest=output/'examples'
    dest.mkdir(exist_ok=True)
    records=[]
    for i in config['example_indices']:
        path=run/'data'/'examples'/f'{i:06d}.npz'
        with np.load(path) as a:
            x,clean,noisy,restored=(a[k].astype(np.float32) for k in ('original','clean','noisy','restored'))
        fig,axes=plt.subplots(3,6,figsize=(15,8))
        for ax in axes.flat:
            ax.axis('off')
        for ax,im,title in [(axes[0,0],x,'Original'),(axes[1,0],clean,'Clean reconstruction')]:
            ax.imshow(im.transpose(1,2,0).clip(0,1))
            ax.set_title(title,fontsize=9)
        for j,n in enumerate(LEVELS):
            for row,im,title in ((0,noisy[j],f'Noise {n}'),(1,restored[j],f'Restored {n}')):
                axes[row,j+1].imshow(im.transpose(1,2,0).clip(0,1))
                axes[row,j+1].set_title(title,fontsize=9)
            e=(x-restored[j]).mean(0)
            limit=max(np.quantile(np.abs(e),.99),1e-7)
            axes[2,j+1].imshow(e,cmap='coolwarm',vmin=-limit,vmax=limit)
            axes[2,j+1].set_title(f'Error {n}',fontsize=9)
        fig.suptitle(f"{rows[i]['generator']} | {rows[i]['label']} | index {i}")
        fig.tight_layout()
        name=f'{i:06d}_views.png'
        fig.savefig(dest/name,dpi=115)
        plt.close(fig)
        fig,axes=plt.subplots(3,3,figsize=(9,9))
        for j,(a,b) in enumerate(PAIRS):
            e=x-restored[LEVELS.index(a)]
            u=restored[LEVELS.index(a)]-restored[LEVELS.index(b)]
            for ax,im,title in zip(axes[j],(e,u,e*u),('Error E','Update U','E × U')):
                field=im.mean(0)
                limit=max(np.quantile(np.abs(field),.99),1e-7)
                p=ax.imshow(field,cmap='coolwarm',vmin=-limit,vmax=limit)
                ax.set_title(f'{a}/{b} | {title}',fontsize=9)
                ax.axis('off')
                fig.colorbar(p,ax=ax,shrink=.65)
        fig.tight_layout()
        residual=f'{i:06d}_residuals.png'
        fig.savefig(dest/residual,dpi=115)
        plt.close(fig)
        records.append((i,*[rows[i][k] for k in MANIFEST_FIELDS],name,residual))
    write_csv(dest/'selection.csv',('index',*MANIFEST_FIELDS,'views','residuals'),records)


def analyze(run,args):
    config,rows,values,curves,sizes,joint,cids,cvalues,ccurves=load_run(run)
    labels,groups=groups_and_labels(rows)
    if any(labels[idx].all() or not labels[idx].any() for idx in groups.values()):
        raise ValueError('Each generator needs both labels')
    scores=score_dict(values)
    path=args.rigid_scores
    if path is None:
        path=next((p for p in (Path('results/gram_vitl_512/scores.csv'),
                               Path('gram_results/gram_vitl_512/scores.csv')) if p.is_file()),None)
        if path is not None:
            try:
                scores[RIGID]=rigid_baseline(path,rows)
            except ValueError as exc:
                print(f'Optional RIGID comparison skipped: {exc}',flush=True)
                path=None
    else:
        scores[RIGID]=rigid_baseline(path,rows)
    for label,previous in (('VAE',args.vae_scores),('FFDNet',args.ffdnet_scores)):
        if previous:
            scores.update(load_previous_scores(previous,rows,label))
    output=run/'report'
    output.mkdir(exist_ok=True)
    print(f'{config["model_id"]}: analyzing {len(rows):,} images and {len(cids):,} controls',flush=True)
    raw=summarize(scores,labels,groups)
    write_csv(output/'summary.csv',SUMMARY_FIELDS,raw)
    comparison_table(output,raw,groups)
    pilot=np.array(config['pilot_indices'],dtype=int)
    discovery=np.isin(np.arange(len(rows)),pilot)
    write_csv(output/'scores.csv',(*MANIFEST_FIELDS,'native_width','native_height','discovery',*scores),
              ((*[r[k] for k in MANIFEST_FIELDS],*sizes[i],int(discovery[i]),*(v[i] for v in scores.values()))
               for i,r in enumerate(rows)))
    directions,oriented,held,stats=direction_report(output,scores,labels,groups,pilot)
    matched=native_matching(sizes,labels,groups,args.seed)
    # Keep directions fixed for all additional comparisons.
    write_csv(output/'native_size_matched.csv',SUMMARY_FIELDS,summarize(oriented,labels,groups,matched))
    write_csv(output/'native_sizes.csv',('generator','label','width','height','n'),
              ((g,label,*sz,int(n)) for g,idx in groups.items() for label,fake in [('real',False),('fake',True)]
               for sz,n in zip(*np.unique(sizes[idx[labels[idx]==fake]],axis=0,return_counts=True))))
    matched_stats=[]
    for tag,names in [('variance_and_frequency',('input_variance','high_frequency_energy')),
                      ('clean_mse_and_frequency',('clean_mse','high_frequency_energy')),
                      *((f'weak_{n}_mse_and_frequency',(f'1F_{n}__mse','high_frequency_energy'))
                        for n in LEVELS)]:
        take=statistic_matching(scores,labels,groups,names,args.seed)
        if tag.startswith('weak_'):
            n=int(tag.split('_')[1])
            prefixes=(f'1F_{n}__',*(f'2F_{a}_{b}__' for a,b in PAIRS if a==n))
            chosen={k:v for k,v in oriented.items() if k.startswith(prefixes) or k==RIGID or k=='negative_clean_mse'}
        else:
            chosen=oriented
        matched_stats.extend((tag,*r) for r in summarize(chosen,labels,groups,take))
    write_csv(output/'statistic_matched_auroc.csv',('matched_variables',*SUMMARY_FIELDS),matched_stats)
    print('Rendering conditional curves and paired controls...',flush=True)
    write_csv(output/'conditional_curves.csv',CURVE_FIELDS,curve_report(output,curves,labels,groups,'main',True))
    save_plots(output,config,oriented,labels,groups,held,stats,joint)
    control_report(output,config,rows,scores,curves,cids,cvalues,ccurves,directions)
    render_examples(run,output,rows,config)
    (output/'audit.json').write_text(json.dumps(dict(
        config=config,images=len(rows),controls=len(cids),discovery_images=len(pilot),
        heldout_images=len(np.setdiff1d(np.arange(len(rows)),pilot)),native_matched_images=len(matched),
        rigid_scores=str(path) if path else None,vae_scores=str(args.vae_scores) if args.vae_scores else None,
        ffdnet_scores=str(args.ffdnet_scores) if args.ffdnet_scores else None,
        main_score_direction='summary.csv raw fake-high; heldout and control fixed direction chosen on discovery macro',
        joint_histogram='pixel counts, edge bins include under/overflow',
        interpretation='JiT predicts clean pixels conditional on time; MMSE optimality is empirical'),indent=2),encoding='utf-8')
    macro={r[0]:r[7] for r in stats if r[1]=='macro'}
    print(f'{config["model_id"]} | '+('held-out' if len(pilot) and len(held)<len(rows) else 'raw')+' macro AUROC')
    for method in ('negative_clean_mse',*(f'{m}__linear_projection' for m in METHODS),RIGID):
        if method in macro:
            print(f'{method:42s} {macro[method]:.4f}')
    print(f'Report: {output}',flush=True)
    # Return compact summaries so that full pixel statistics are released before next model.
    return config,rows,directions,stats


def compare_models(runs,results):
    if len(results)!=2:
        return
    (a,rows_a,da,sa),(b,rows_b,db,sb)=results
    if rows_a!=rows_b or a['pilot_indices']!=b['pilot_indices'] or a['seed']!=b['seed']:
        raise ValueError('Model comparison requires identical manifest, seed and discovery subset')
    ma,mb=({(r[0],r[1]):r[7] for r in s} for s in (sa,sb))
    common=sorted(ma.keys()&mb.keys())
    output=runs[-1]/'report'
    write_csv(output/'model_scaling_comparison.csv',
              ('method','generator','first_model','second_model','first_direction','second_direction',
               'first_auroc','second_auroc','second_minus_first'),
              ((m,g,a['model_id'],b['model_id'],da[m],db[m],ma[m,g],mb[m,g],mb[m,g]-ma[m,g]) for m,g in common))
    print(f'Model comparison: {output/"model_scaling_comparison.csv"}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,nargs='+',required=True,help='One or both JiT result directories')
    parser.add_argument('--rigid-scores',type=Path)
    parser.add_argument('--vae-scores',type=Path,help='Optional results/vae_full/report/scores.csv')
    parser.add_argument('--ffdnet-scores',type=Path,help='Optional results/ffdnet_full/report/scores.csv')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    results=[analyze(run,args) for run in args.run]
    compare_models(args.run,results)


if __name__=='__main__':
    main()
