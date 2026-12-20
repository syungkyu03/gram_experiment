"""GenImage VAE reconstruction residual experiment (one- and two-pass scores)."""

import argparse
import csv
import io
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset

from dataset import MANIFEST_FIELDS, read_image_manifest, select_images


MODEL_ID = 'stabilityai/sd-vae-ft-mse'
BINS = 16
HIST_BINS = 32
HIST_LIMIT = .25
METHODS = ('1F', '2F')
METRICS = ('energy', 'linear', 'abs_linear', 'cosine', 'abs_cosine', 'cubic',
           'abs_cubic', 'sign', 'conditional_error', 'normalized_conditional_error',
           'crossfit_conditional_error', 'crossfit_normalized_conditional_error',
           'channel_mean_error_energy', 'conditional_excess')
BASELINES = ('clean_mse', 'clean_l1', 'weak_mse', 'strong_mse', 'input_variance',
             'input_kurtosis', 'high_frequency_energy', 'error_noise_dot',
             'weak_out_of_range', 'strong_out_of_range', 'weak_output_out_of_range',
             'strong_output_out_of_range')
CONDITIONS = ('jpeg95', 'blur', 'vae_reconstruction', 'repeat_noise', 'clipped_noise',
              'shuffled_residual')
FFDNET_METRICS = (*METRICS, 'linear_projection')
FFDNET_CONDITIONS = tuple('ffdnet_reconstruction' if c == 'vae_reconstruction' else c
                          for c in CONDITIONS)


class VAEImages(Dataset):
    def __init__(self, rows, size):
        self.rows, self.size = rows, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.rows[index]['path']) as source:
            source.seek(0)
            image = ImageOps.exif_transpose(source).convert('RGB')
            native = image.size
            rgb = np.array(image.resize((self.size, self.size), Image.Resampling.BICUBIC))
        return index, torch.from_numpy(rgb).permute(2, 0, 1), torch.tensor(native)


def stratified_indices(rows, count, seed):
    groups = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[row['generator'], row['label']].append(idx)
    rng = random.Random(seed)
    return sorted(i for group in sorted(groups)
                  for i in rng.sample(groups[group], min(count, len(groups[group]))))


def atomic_npz(path, **arrays):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)


def fraction_outside(x):
    return ((x < 0) | (x > 1)).float().mean((1, 2, 3))


def noise_like(x, indices, seed, repeat=0):
    # Per-image pseudorandom streams keep controls paired and resume reproducible.
    noises = []
    for stream in range(2):
        values = []
        for idx in indices:
            generator = torch.Generator(device=x.device)
            generator.manual_seed((seed + 1000003 * int(idx) + 100003 * repeat + stream) % (2**63))
            values.append(torch.randn(x.shape[1:], device=x.device, generator=generator))
        noises.append(torch.stack(values))
    return noises


def jpeg_images(x):
    output = []
    for rgb in x.mul(255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy():
        with io.BytesIO() as buffer:
            Image.fromarray(rgb).save(buffer, format='JPEG', quality=95, subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as image:
                output.append(np.array(image.convert('RGB')))
    return torch.from_numpy(np.stack(output)).permute(0, 3, 1, 2).to(x.device).float() / 255


def blur_images(x):
    # Gaussian sigma=1 resized pixel, radius=3, reflect padding.
    t = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
    k = (-t.square() / 2).exp()
    k /= k.sum()
    kernel = (k[:, None] * k[None, :]).expand(3, 1, -1, -1)
    return F.conv2d(F.pad(x, (3, 3, 3, 3), mode='reflect'), kernel, groups=3)


def shuffled(v, indices, seed):
    output = []
    flat = v.flatten(2)
    for i, idx in enumerate(indices):
        generator = torch.Generator(device=v.device)
        generator.manual_seed((seed + 1000003 * int(idx) + 77777) % (2**63))
        perm = torch.randperm(flat.shape[-1], generator=generator, device=v.device)
        output.append(flat[i, :, perm])
    return torch.stack(output).reshape_as(v)


def joint_counts(error, variable):
    # Outer bins include under/overflow. Rows=error, columns=condition variable.
    def bucket(a):
        return ((a + HIST_LIMIT) * (HIST_BINS / (2 * HIST_LIMIT))).floor().long().clamp(0, HIST_BINS - 1)

    code = (bucket(error) * HIST_BINS + bucket(variable)).flatten(1)
    histogram = torch.zeros((len(error), HIST_BINS**2), dtype=torch.int32, device=error.device)
    histogram.scatter_add_(1, code, torch.ones_like(code, dtype=torch.int32))
    return histogram.reshape(-1, HIST_BINS, HIST_BINS)


def residual_scores(error, variable, histogram=False):
    """Channel-wise empirical quantile bins and spatial cross-prediction.

    Bin boundaries depend only on V. Held-out E values never enter bin means
    used to predict their own spatial half.
    """
    e, v = error.flatten(2), variable.flatten(2)
    batch, channels, pixels = e.shape
    order = v.argsort(dim=-1)
    v_sorted, e_sorted = v.gather(-1, order), e.gather(-1, order)
    # Quantile boundaries with ties kept together.
    boundaries = v_sorted[..., torch.arange(1, BINS, device=v.device) * pixels // BINS]
    groups = torch.searchsorted(boundaries.contiguous(), v_sorted.contiguous(), right=True)
    zeros = torch.zeros((batch, channels, BINS), device=e.device, dtype=e.dtype)
    counts = zeros.scatter_add(-1, groups, torch.ones_like(e_sorted))
    sums = zeros.scatter_add(-1, groups, e_sorted)
    variable_sums = zeros.scatter_add(-1, groups, v_sorted)
    means = sums / counts.clamp_min(1)
    ce = (counts * means.square()).sum((1, 2)) / (channels * pixels)
    mse = e.square().mean((1, 2))
    energy = v.square().mean((1, 2))
    linear = (e * v).mean((1, 2))
    cosine = linear / (mse * energy).sqrt().clamp_min(1e-20)
    cubic = (e * v.pow(3)).mean((1, 2))
    sign = (e * v.sign()).mean((1, 2))
    # Two disjoint spatial halves using a checkerboard of 32px tiles.
    h, w = error.shape[-2:]
    half = ((torch.arange(h, device=e.device)[:, None] // 32
             + torch.arange(w, device=e.device)[None, :] // 32) % 2).flatten()
    # Ensure both halves for small test sizes too.
    if h <= 32 and w <= 32:
        half = (torch.arange(h, device=e.device)[:, None] >= h // 2).expand(h, w).flatten().long()
    side = half[order]
    c0 = zeros.scatter_add(-1, groups, (side == 0).float())
    s0 = zeros.scatter_add(-1, groups, e_sorted * (side == 0))
    c1, s1 = counts - c0, sums - s0
    m0, m1 = s0 / c0.clamp_min(1), s1 / c1.clamp_min(1)
    # Held-out improvement over predicting zero. Empty training bins predict zero.
    cross = (2 * (m0 * s1 + m1 * s0) - c1 * m0.square()
             - c0 * m1.square()).sum((1, 2)) / (channels * pixels)
    channel_bias = e.mean(-1).square().mean(1)
    scores = torch.stack((energy, linear, linear.abs(), cosine, cosine.abs(), cubic,
                          cubic.abs(), sign, ce, ce / mse.clamp_min(1e-20),
                          cross, cross / mse.clamp_min(1e-20), channel_bias,
                          ce - channel_bias), dim=1)
    # Store count, sum of E, sum of V for later pooled and per-image curves.
    curves = torch.stack((counts, sums, variable_sums), dim=-1)
    hist = joint_counts(error, variable) if histogram else None
    return scores, curves, hist


def baselines(x, clean, weak, strong, ys, yt):
    axes = (1, 2, 3)
    e = x - weak
    centered = x - x.mean((2, 3), keepdim=True)
    variance = centered.square().mean((2, 3))
    kurtosis = (centered.pow(4).mean((2, 3)) / variance.square().clamp_min(1e-20)).mean(1)
    high = ((x[..., 1:, :] - x[..., :-1, :]).square().mean(axes)
            + (x[..., :, 1:] - x[..., :, :-1]).square().mean(axes)) / 2
    return torch.stack(((x-clean).square().mean(axes), (x-clean).abs().mean(axes),
                        e.square().mean(axes), (x-strong).square().mean(axes),
                        variance.mean(1), kurtosis, high, (e * (ys-x)).mean(axes),
                        fraction_outside(ys), fraction_outside(yt),
                        fraction_outside(weak), fraction_outside(strong)), dim=1)


@torch.inference_mode()
def reconstruct(model, x, sigma=0.0):
    # AutoencoderKL expects [-1,1]; preserve out-of-range observations in the
    # main experiment and retain raw decoder outputs for all residual scores.
    latent = model.encode(2 * x - 1).latent_dist.mode()
    return (model.decode(latent).sample.float() + 1) / 2


@torch.inference_mode()
def score_batch(model, x, indices, config, *, repeat=0, clip=False, histogram=False, clean=None,
                shuffle_only=False, views=None, restore=reconstruct):
    if views is None:
        a, b = noise_like(x, indices, config['seed'], repeat)
        ys = x + config['weak'] * a
        if clip:
            ys = ys.clamp(0, 1)
        yt = ys + (config['strong']**2 - config['weak']**2)**.5 * b
        if clip:
            yt = yt.clamp(0, 1)
        if clean is None:
            clean = restore(model, x, 0.0)
        weak = restore(model, ys, config['weak'])
        strong = restore(model, yt, config['strong'])
    else:
        clean, ys, yt, weak, strong = views
    e, r, u = x - weak, ys - weak, weak - strong
    if shuffle_only:
        r, u = shuffled(r, indices, config['seed']), shuffled(u, indices, config['seed'])
    outputs = [residual_scores(e, v, histogram) for v in (r, u)]
    residual_values = [o[0] for o in outputs]
    if '2F__linear_projection' in config.get('score_names', ()):
        # MSE reduction from a least-squares fit E ~= alpha * V through the origin.
        residual_values = [torch.cat((v, (v[:, 1].square() /
                           v[:, 0].clamp_min(1e-20))[:, None]), dim=1) for v in residual_values]
    scores = torch.cat((baselines(x, clean, weak, strong, ys, yt), *residual_values), dim=1)
    curves = torch.stack([o[1] for o in outputs], dim=1)
    hist = torch.stack([o[2] for o in outputs], dim=1) if histogram else None
    return scores, curves, hist, (clean, ys, yt, weak, strong)


def save_examples(folder, indices, selected, images, views):
    clean, ys, yt, weak, strong = views
    for j, i in enumerate(indices):
        if i in selected:
            atomic_npz(folder / f'{i:06d}.npz',
                       views=torch.stack((images[j], clean[j], ys[j], yt[j], weak[j], strong[j]))
                       .cpu().numpy().astype(np.float16))


def as_numpy(value):
    result = value.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite VAE experiment result')
    return result


def load_model(config, device):
    from dotenv import load_dotenv
    from diffusers import AutoencoderKL
    from huggingface_hub import snapshot_download

    load_dotenv(Path(__file__).resolve().parent / '.env')
    snapshot = snapshot_download(config['model_id'], revision=config['revision'],
                                 allow_patterns=['config.json', 'diffusion_pytorch_model.safetensors'])
    return (AutoencoderKL.from_pretrained(snapshot, local_files_only=True, torch_dtype=torch.float32)
            .requires_grad_(False).eval().to(device))


def main(*, model_kind='vae', model_loader=load_model, restore=reconstruct):
    is_ffdnet = model_kind == 'ffdnet'
    metrics = FFDNET_METRICS if is_ffdnet else METRICS
    conditions = FFDNET_CONDITIONS if is_ffdnet else CONDITIONS
    parser = argparse.ArgumentParser(description=f'GenImage {model_kind.upper()} residual experiment')
    parser.add_argument('--name', required=True)
    parser.add_argument('--output-root', type=Path, default=Path('results'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--data-root', default='/data/AIGI/GenImage')
    parser.add_argument('--samples', default='all', help='Images per generator and label, or all')
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--weak', type=float, default=10/255)
    parser.add_argument('--strong', type=float, default=25/255)
    parser.add_argument('--model', default='cszn/KAIR/ffdnet_color.pth' if is_ffdnet else MODEL_ID)
    parser.add_argument('--revision', default='v1.0' if is_ffdnet else '31f26fdeee1355a5c34592e401dd41e45d25a493',
                        help='Model weight release or revision')
    parser.add_argument('--controls-per-group', type=int, default=100,
                        help='Paired controls per generator and label (0 disables)')
    parser.add_argument('--examples-per-group', type=int, default=2)
    parser.add_argument('--pilot-per-group', type=int, default=500,
                        help='Mark a discovery subset for separate held-out evaluation')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ('', '.', '..'):
        parser.error('Run name must be a directory name')
    if args.size < 32 or args.size % 8 or args.batch_size < 1 or args.num_workers < 0:
        parser.error('Size must be >=32 and divisible by 8; batch size positive; workers nonnegative')
    if not 0 < args.weak < args.strong or min(args.controls_per_group, args.examples_per_group,
                                               args.pilot_per_group) < 0:
        parser.error('Require 0 < weak < strong and nonnegative subset sizes')
    if is_ffdnet and args.strong > 75/255:
        parser.error('FFDNet supports noise standard deviations up to 75/255')
    samples = None if args.samples == 'all' else int(args.samples)
    if samples is not None and samples < 1:
        parser.error('Samples must be positive')
    rows = read_image_manifest(args.manifest) if args.manifest else select_images(args.data_root, None, args.seed)
    if samples is not None:
        counts = defaultdict(int)
        for row in rows:
            counts[row['generator'], row['label']] += 1
        if min(counts.values()) < samples:
            parser.error('Not enough images per generator and label')
        rows = [rows[i] for i in stratified_indices(rows, samples, args.seed)]
    data = args.output_root / args.name / 'data'
    controls = set(stratified_indices(rows, args.controls_per_group, args.seed+1))
    examples = set(stratified_indices(rows, args.examples_per_group, args.seed+2))
    pilot = stratified_indices(rows, args.pilot_per_group, args.seed+3)
    score_names = [*BASELINES, *(f'{m}__{s}' for m in METHODS for s in metrics)]
    group_names = sorted({(r['generator'], r['label']) for r in rows})
    group_ids = np.array([group_names.index((r['generator'], r['label'])) for r in rows])
    config = dict(schema=1, model_id=args.model, revision=args.revision, size=args.size,
                  batch_size=args.batch_size, seed=args.seed, weak=args.weak, strong=args.strong,
                  bins=BINS, hist_bins=HIST_BINS, hist_limit=HIST_LIMIT, score_names=score_names,
                  groups=[list(g) for g in group_names], conditions=list(conditions),
                  control_indices=sorted(controls), example_indices=sorted(examples), pilot_indices=pilot,
                  preprocess='EXIF, RGB, bicubic square resize, [0,1]; VAE input 2*x-1',
                  precision='float32', latent='mode', main_clip=False,
                  forward_count_main=3, jpeg_quality=95, blur_sigma=1,
                  crossfit='32px spatial checkerboard; held-out MSE improvement',
                  high_frequency='mean squared horizontal/vertical finite difference',
                  control_order='JPEG/blur applied after resize; VAE control uses clipped clean reconstruction')
    if is_ffdnet:
        config.update(model_kind='ffdnet', preprocess='EXIF, RGB, bicubic square resize, [0,1]; FFDNet RGB input',
                      latent=None, clean_sigma=0.0, noise_conditioning='sigma in [0,1], matched to input noise level',
                      control_order='JPEG/blur applied after resize; FFDNet control uses clipped sigma=0 output')
    if args.resume:
        if json.loads((data/'config.json').read_text(encoding='utf-8')) != config:
            parser.error('Resume requires the identical configuration')
        if read_image_manifest(data/'manifest.csv') != rows:
            parser.error('Resume requires the identical manifest')
    else:
        data.mkdir(parents=True, exist_ok=False)
        (data/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        with (data/'manifest.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    example_dir = data/'examples'
    example_dir.mkdir(exist_ok=True)
    start_index = 0
    for path in sorted(data.glob('shard_*.npz')):
        end = min(start_index + args.batch_size, len(rows))
        with np.load(path) as shard:
            if path.name != f'shard_{start_index:06d}.npz' or end == start_index or not np.array_equal(
                    shard['indices'], np.arange(start_index, end)):
                raise ValueError(f'Invalid shard sequence at {path}')
        start_index = end
    if start_index == len(rows):
        print(f'All {len(rows):,} images already scored at {data}')
        return

    model = model_loader(config, args.device)
    loader = DataLoader(Subset(VAEImages(rows, args.size), range(start_index, len(rows))),
                        batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=torch.device(args.device).type == 'cuda')
    start = time.monotonic()
    last_print = start - 10
    print(f'{len(rows):,} images | {len(controls):,} paired controls | {args.size}px | batch {args.batch_size}', flush=True)
    for idx, rgb, native in loader:
        indices = idx.tolist()
        x = rgb.to(args.device, non_blocking=True).float() / 255
        scores, curves, hist, views = score_batch(model, x, indices, config, histogram=True, restore=restore)
        save_examples(example_dir, indices, examples, x, views)
        present_groups, inverse = np.unique(group_ids[idx.numpy()], return_inverse=True)
        hist_sum = np.zeros((len(present_groups), len(METHODS), HIST_BINS, HIST_BINS), dtype=np.int64)
        np.add.at(hist_sum, inverse, as_numpy(hist))
        local = [j for j,i in enumerate(indices) if i in controls]
        control_values, control_curves = [], []
        if local:
            ids = [indices[j] for j in local]
            subset = x[local]
            saved = tuple(v[local] for v in views)
            for condition in conditions:
                clean = None
                if condition == 'jpeg95':
                    modified = jpeg_images(subset)
                elif condition == 'blur':
                    modified = blur_images(subset)
                elif condition in ('vae_reconstruction', 'ffdnet_reconstruction'):
                    modified = saved[0].clamp(0, 1)
                else:
                    modified, clean = subset, saved[0]
                values, conditional, _, _ = score_batch(
                    model, modified, ids, config, repeat=int(condition == 'repeat_noise'),
                    clip=condition == 'clipped_noise', clean=clean,
                    views=saved if condition == 'shuffled_residual' else None,
                    shuffle_only=condition == 'shuffled_residual', restore=restore)
                control_values.append(as_numpy(values))
                control_curves.append(as_numpy(conditional))
        atomic_npz(data/f'shard_{indices[0]:06d}.npz', indices=idx.numpy(), native_sizes=native.numpy(),
                   scores=as_numpy(scores), curves=as_numpy(curves), hist_groups=present_groups,
                   joint_hist=hist_sum, control_indices=np.array([indices[j] for j in local], dtype=np.int64),
                   control_scores=np.stack(control_values, axis=1) if local else np.empty((0,len(conditions),len(score_names)),np.float32),
                   control_curves=np.stack(control_curves, axis=1) if local else np.empty((0,len(conditions),2,3,BINS,3),np.float32))
        done, now = indices[-1]+1, time.monotonic()
        if now-last_print >= 10 or done == len(rows):
            rate = (done-start_index)/max(now-start, 1e-6)
            print(f'{done:,}/{len(rows):,} | {rate:.2f} img/s | ETA {(len(rows)-done)/rate/60:.1f} min', flush=True)
            last_print = now


if __name__ == '__main__':
    main()
