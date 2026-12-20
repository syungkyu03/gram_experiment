"""GenImage JiT-B/32 and JiT-L/32 residual experiment at five nested noise levels."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import MANIFEST_FIELDS, read_image_manifest, select_images
from experiment_vae import (
    BINS, HIST_BINS, HIST_LIMIT, BASELINES, FFDNET_METRICS, VAEImages,
    as_numpy, atomic_npz, baselines, blur_images, fraction_outside, jpeg_images,
    load_model as load_vae, reconstruct as vae_reconstruct, residual_scores,
    joint_counts, shuffled, stratified_indices,
)


MODELS = ('JiT-B/32', 'JiT-L/32')
LEVELS = (10, 25, 75, 150, 300)
PAIRS = ((10, 25), (75, 150), (150, 300))
METHODS = tuple(f'1F_{n}' for n in LEVELS) + tuple(f'2F_{a}_{b}' for a, b in PAIRS)
METRICS = FFDNET_METRICS
COMMON = ('clean_mse', 'clean_l1', 'input_variance', 'input_kurtosis', 'high_frequency_energy')
NOISE_BASELINES = ('mse', 'l1', 'error_noise_dot', 'input_out_of_range', 'output_out_of_range')
CONDITIONS = ('jpeg95', 'blur', 'jit_reconstruction', 'repeat_noise', 'clipped_noise',
              'shuffled_residual', 'vae_reconstruction')
SCORE_NAMES = (*COMMON,
               *(f'1F_{n}__{metric}' for n in LEVELS for metric in NOISE_BASELINES),
               *(f'{method}__{metric}' for method in METHODS for metric in METRICS))
VAE_CONFIG = {'model_id': 'stabilityai/sd-vae-ft-mse',
              'revision': '31f26fdeee1355a5c34592e401dd41e45d25a493'}
# Keep the original +/-0.25 range for weak perturbations and widen stronger
# conditions to avoid collapsing most of their probability mass into edge bins.
HIST_LIMITS = [[max(HIST_LIMIT, min(1.0, 2*n/255)), max(HIST_LIMIT, 3*n/255)] for n in LEVELS]
HIST_LIMITS += [[max(HIST_LIMIT, min(1.0, 2*a/255)), max(HIST_LIMIT, 2*b/255)] for a,b in PAIRS]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_model(args):
    # Use the author's PyTorch architecture and the first EMA weights used in
    # the official evaluation. Avoid importing the training/sampling stack.
    sys.path.insert(0, str(args.jit_repo.resolve()))
    from model_jit import JiT_models

    model = JiT_models[args.model](input_size=512, in_channels=3, num_classes=1000,
                                 attn_drop=0.0, proj_drop=0.0)
    # The official training checkpoint contains argparse.Namespace metadata.
    # mmap avoids reading optimizer and other unused weight copies into RAM.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if 'model_ema1' not in checkpoint:
        raise ValueError('Expected the official JiT checkpoint containing model_ema1')
    metadata = checkpoint.get('args')
    if metadata is not None:
        metadata = metadata if isinstance(metadata, dict) else vars(metadata)
        for key, expected in (('model', args.model), ('img_size', 512), ('noise_scale', 2.0),
                              ('class_num', 1000)):
            if key in metadata and metadata[key] != expected:
                raise ValueError(f'Checkpoint {key}={metadata[key]!r}, expected {expected!r}')
    state = checkpoint['model_ema1']
    if all(name.startswith('net.') for name in state):
        state = {name.removeprefix('net.'): value for name, value in state.items()}
    model.load_state_dict(state, strict=True)
    del state, checkpoint
    return model.requires_grad_(False).eval().to(device=args.device, dtype=torch.float32)


@torch.inference_mode()
def reconstruct(model, y, sigma):
    # Official JiT uses x in [-1,1], z_t = t*x+(1-t)*N(0,4I) at 512px.
    # For y=x_rgb+N(0,sigma^2 I) in [0,1] units, z=t*(2*y-1).
    t = 1.0 / (1.0 + sigma)
    z = t * (2 * y - 1)
    times = y.new_full((len(y),), t)
    labels = torch.full((len(y),), 1000, device=y.device, dtype=torch.long)
    # Single unconditional network evaluation, directly predicts clean RGB.
    return (model(z, times, labels).float()+1)/2


def noise_increment(x, indices, seed, repeat, stream):
    # Match the VAE/FFDNet seeds for streams 0 and 1 at 10 and 25.
    samples = []
    for idx in indices:
        rng = torch.Generator(device=x.device)
        rng.manual_seed((seed + 1000003 * int(idx) + 100003 * repeat + stream) % (2**63))
        samples.append(torch.randn(x.shape[1:], device=x.device, generator=rng))
    return torch.stack(samples)


@torch.inference_mode()
def create_views(model, x, indices, seed, repeat=0, clip=False, clean=None):
    clean = reconstruct(model, x, 0.0) if clean is None else clean
    noisy, restored = {}, {}
    y, previous = x, 0.0
    for stream, n in enumerate(LEVELS):
        sigma = n/255
        y = y + math.sqrt(sigma**2-previous**2) * noise_increment(x, indices, seed, repeat, stream)
        if clip:
            y = y.clamp(0, 1)
        noisy[n] = y
        restored[n] = reconstruct(model, y, sigma)
        previous = sigma
    return clean, noisy, restored


def score_residual(error, variable, histogram, hist_limits):
    # CE, cross-fitted CE and all other metrics follow the VAE/FFDNet code.
    values, curves, _ = residual_scores(error, variable, histogram=False)
    e_limit, v_limit = hist_limits
    hist = (joint_counts(error*(HIST_LIMIT/e_limit), variable*(HIST_LIMIT/v_limit))
            if histogram else None)
    energy, linear = values[:, 0], values[:, 1]
    projection = linear.square() / energy.clamp_min(1e-20)
    return torch.cat((values, projection[:, None]), dim=1), curves, hist


@torch.inference_mode()
def score_views(x, views, indices, seed, histogram=False, shuffle=False):
    clean, noisy, restored = views
    # Shared scalar input and clean reconstruction statistics.
    common = baselines(x, clean, restored[10], restored[25], noisy[10], noisy[25])
    common = common[:, [BASELINES.index(name) for name in COMMON]]
    base, errors, residuals, curves, histograms = [], {}, [], [], []
    axes = (1, 2, 3)
    for j,n in enumerate(LEVELS):
        error = errors[n] = x-restored[n]
        base.append(torch.stack((error.square().mean(axes), error.abs().mean(axes),
                                (error*(noisy[n]-x)).mean(axes), fraction_outside(noisy[n]),
                                fraction_outside(restored[n])), dim=1))
        variable = noisy[n]-restored[n]
        if shuffle:
            variable = shuffled(variable, indices, seed)
        score, curve, hist = score_residual(error, variable, histogram, HIST_LIMITS[j])
        residuals.append(score)
        curves.append(curve)
        if histogram:
            histograms.append(hist)
    for j,(a,b) in enumerate(PAIRS, start=len(LEVELS)):
        variable = restored[a]-restored[b]
        if shuffle:
            variable = shuffled(variable, indices, seed)
        score, curve, hist = score_residual(errors[a], variable, histogram, HIST_LIMITS[j])
        residuals.append(score)
        curves.append(curve)
        if histogram:
            histograms.append(hist)
    return (torch.cat((common, *base, *residuals), dim=1),
            torch.stack(curves, dim=1),
            torch.stack(histograms, dim=1) if histogram else None)


def select_views(views, local):
    clean, noisy, restored = views
    return clean[local], {n: noisy[n][local] for n in LEVELS}, {n: restored[n][local] for n in LEVELS}


def save_examples(folder, indices, selected, x, views):
    clean, noisy, restored = views
    for j, idx in enumerate(indices):
        if idx in selected:
            # Only selected examples keep pixel arrays. Main shards contain
            # scalar and quantile statistics exclusively.
            atomic_npz(folder/f'{idx:06d}.npz',
                       original=x[j].cpu().numpy().astype(np.float16),
                       clean=clean[j].cpu().numpy().astype(np.float16),
                       noisy=torch.stack([noisy[n][j] for n in LEVELS]).cpu().numpy().astype(np.float16),
                       restored=torch.stack([restored[n][j] for n in LEVELS]).cpu().numpy().astype(np.float16))


def make_config(args, rows):
    controls = stratified_indices(rows, args.controls_per_group, args.seed+1)
    examples = stratified_indices(rows, args.examples_per_group, args.seed+2)
    discovery = stratified_indices(rows, args.pilot_per_group, args.seed+3)
    groups = sorted({(r['generator'], r['label']) for r in rows})
    conditions = CONDITIONS[:-1] if args.no_vae_control else CONDITIONS
    repo_revision = subprocess.check_output(
        ['git', '-C', str(args.jit_repo), 'rev-parse', 'HEAD'], text=True).strip()
    print(f'Checking checkpoint hash: {args.checkpoint}', flush=True)
    return dict(schema=1, model_kind='jit', model_id=args.model, revision=repo_revision,
                checkpoint_sha256=sha256_file(args.checkpoint), model_weights='model_ema1',
                size=512, batch_size=args.batch_size, seed=args.seed, precision='float32',
                levels=list(LEVELS), pairs=[list(pair) for pair in PAIRS],
                timesteps={str(n): 1/(1+n/255) for n in LEVELS},
                noise_scale=2.0, clean_t=1.0, label=1000, cfg=False,
                bins=BINS, hist_bins=HIST_BINS, hist_limit=HIST_LIMIT, hist_limits=HIST_LIMITS, main_clip=False,
                methods=list(METHODS), score_names=list(SCORE_NAMES),
                groups=[list(g) for g in groups], conditions=list(conditions),
                control_indices=controls, example_indices=examples, pilot_indices=discovery,
                preprocess='EXIF, RGB, bicubic square resize to 512, pixels [0,1]; z=t*(2*y-1)',
                noise='nested additive AWGN with independent variance increments',
                crossfit='32px spatial checkerboard; held-out MSE improvement',
                jpeg_quality=95, blur_sigma=1,
                vae_control=None if args.no_vae_control else VAE_CONFIG,
                forward_count_main=6,
                forward_count_control={c: (0 if c=='shuffled_residual' else
                    5 if c in ('repeat_noise','clipped_noise') else 6) for c in conditions})


def initialize_run(data, rows, config, resume):
    if resume:
        if json.loads((data/'config.json').read_text(encoding='utf-8')) != config:
            raise ValueError('Resume requires the identical configuration and checkpoint')
        if read_image_manifest(data/'manifest.csv') != rows:
            raise ValueError('Resume requires the identical manifest')
    else:
        data.mkdir(parents=True, exist_ok=False)
        (data/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        with (data/'manifest.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    (data/'examples').mkdir(exist_ok=True)
    start = 0
    for path in sorted(data.glob('shard_*.npz')):
        end = min(start+config['batch_size'], len(rows))
        with np.load(path) as shard:
            if (path.name != f'shard_{start:06d}.npz' or end==start or
                    not np.array_equal(shard['indices'], np.arange(start,end))):
                raise ValueError(f'Invalid shard sequence at {path}')
        start = end
    return start


def run_controls(model, vae, x, saved, indices, config):
    control_values, control_curves = [], []
    seed = config['seed']
    for condition in config['conditions']:
        clean = None
        if condition == 'shuffled_residual':
            changed, views = x, saved
        else:
            if condition == 'jpeg95':
                changed = jpeg_images(x)
            elif condition == 'blur':
                changed = blur_images(x)
            elif condition == 'jit_reconstruction':
                changed = saved[0].clamp(0,1)
            elif condition == 'vae_reconstruction':
                changed = vae_reconstruct(vae, x).clamp(0,1)
            else:
                changed, clean = x, saved[0]
            views = create_views(model, changed, indices, seed,
                                 repeat=int(condition=='repeat_noise'),
                                 clip=condition=='clipped_noise', clean=clean)
        scores, curves, _ = score_views(changed, views, indices, seed,
                                       shuffle=condition=='shuffled_residual')
        control_values.append(as_numpy(scores))
        control_curves.append(as_numpy(curves))
    return np.stack(control_values, axis=1), np.stack(control_curves, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Official model checkpoint-last.pth')
    parser.add_argument('--jit-repo', type=Path, default=Path('../JiT'))
    parser.add_argument('--output-root', type=Path, default=Path('results'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--data-root', default='/data/AIGI/GenImage')
    parser.add_argument('--samples', default='all', help='Images per generator and label or all')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--controls-per-group', type=int, default=100)
    parser.add_argument('--examples-per-group', type=int, default=2)
    parser.add_argument('--pilot-per-group', type=int, default=500)
    parser.add_argument('--no-vae-control', action='store_true',
                        help='Skip the additional SD VAE pre-reconstruction control')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ('', '.', '..'):
        parser.error('Run name must be a directory name')
    if (args.batch_size < 1 or min(args.num_workers, args.controls_per_group,
                                   args.examples_per_group, args.pilot_per_group) < 0):
        parser.error('Batch size must be positive; other counts must be nonnegative')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {args.checkpoint}')
    if not (args.jit_repo/'model_jit.py').is_file():
        parser.error(f'Official JiT repository not found at {args.jit_repo}')
    rows = read_image_manifest(args.manifest) if args.manifest else select_images(args.data_root, None, args.seed)
    if args.samples != 'all':
        samples = int(args.samples)
        groups = Counter((r['generator'],r['label']) for r in rows)
        if samples < 1 or min(groups.values()) < samples:
            parser.error('Invalid per-group sample count')
        rows = [rows[i] for i in stratified_indices(rows, samples, args.seed)]
    config = make_config(args, rows)
    data = args.output_root/args.name/'data'
    start = initialize_run(data, rows, config, args.resume)
    if start == len(rows):
        print(f'All {len(rows):,} images already scored at {data}', flush=True)
        return
    controls, examples = set(config['control_indices']), set(config['example_indices'])
    group_ids = np.array([config['groups'].index([r['generator'],r['label']]) for r in rows])
    model = load_model(args)
    vae = load_vae(VAE_CONFIG, args.device) if controls and not args.no_vae_control else None
    loader = DataLoader(Subset(VAEImages(rows, 512), range(start,len(rows))),
                        batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=torch.device(args.device).type=='cuda')
    n_controls = len(config['conditions'])
    forward_count = 6*len(rows)+len(controls)*sum(config['forward_count_control'].values())
    print(f'{args.model} | {len(rows):,} images | {len(controls):,} controls | '
          f'{forward_count:,} JiT forwards | batch {args.batch_size}', flush=True)
    clock, last = time.monotonic(), 0
    for idx, rgb, native in loader:
        indices = idx.tolist()
        x = rgb.to(args.device, non_blocking=True).float()/255
        views = create_views(model, x, indices, args.seed)
        scores, curves, hist = score_views(x, views, indices, args.seed, histogram=True)
        save_examples(data/'examples', indices, examples, x, views)
        present, inverse = np.unique(group_ids[idx.numpy()], return_inverse=True)
        joint = np.zeros((len(present),len(METHODS),HIST_BINS,HIST_BINS),np.int64)
        np.add.at(joint, inverse, as_numpy(hist))
        local = [j for j,i in enumerate(indices) if i in controls]
        control_indices = np.array([indices[j] for j in local],dtype=np.int64)
        if local:
            cv, cc = run_controls(model, vae, x[local], select_views(views,local),
                                  control_indices.tolist(),config)
        else:
            cv = np.empty((0,n_controls,len(SCORE_NAMES)),np.float32)
            cc = np.empty((0,n_controls,len(METHODS),3,BINS,3),np.float32)
        atomic_npz(data/f'shard_{indices[0]:06d}.npz',indices=idx.numpy(),
                   native_sizes=native.numpy(),scores=as_numpy(scores),curves=as_numpy(curves),
                   hist_groups=present,joint_hist=joint,control_indices=control_indices,
                   control_scores=cv,control_curves=cc)
        done, now = indices[-1]+1,time.monotonic()
        if now-last>=10 or done==len(rows):
            rate=(done-start)/max(now-clock,1e-6)
            print(f'{done:,}/{len(rows):,} | {rate:.2f} img/s | ETA {(len(rows)-done)/rate/60:.1f} min',flush=True)
            last=now


if __name__=='__main__':
    main()
