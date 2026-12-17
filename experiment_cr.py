"""Run the training-free cross-resolution Gram experiment on GenImage."""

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
from dotenv import load_dotenv
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset

from backbone import Backbone, DINO_BACKBONES
from dataset import MANIFEST_FIELDS, read_image_manifest, select_images


HIGH, LOW, PATCH = 512, 256, 16
GRID = LOW // PATCH
PRIMARY = 'gram_mse'
COMPARISONS = ('cross_resolution', 'resolution_control', 'detail_control')
METRICS = (PRIMARY, 'gram_l1', 'gram_cosine', 'gram_norm_drop', 'centered_mse', 'cka_distance',
           'residual_mse', 'patch_cosine', 'patch_mse', 'cls_cosine')


class CrossResolutionImages(Dataset):
    def __init__(self, rows, jpeg_quality=None):
        self.rows, self.jpeg_quality = rows, jpeg_quality

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path = self.rows[index]['path']
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        native_size = image.size
        if self.jpeg_quality is not None:
            with io.BytesIO() as buffer:
                image.save(buffer, format='JPEG', quality=self.jpeg_quality, subsampling=2)
                buffer.seek(0)
                with Image.open(buffer) as encoded:
                    image = encoded.convert('RGB')
        rgb = np.array(image.resize((HIGH, HIGH), Image.Resampling.BILINEAR))
        return index, torch.from_numpy(rgb).permute(2, 0, 1), torch.tensor(native_size)


def subset_rows(rows, samples, seed):
    if samples is None:
        return rows
    rng = random.Random(seed)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['generator'], row['label']].append(index)
    selected = []
    for group, indices in sorted(groups.items()):
        if len(indices) < samples:
            raise ValueError(f'{group}: found {len(indices)} images, need {samples}')
        selected.extend(rng.sample(indices, samples))
    return [rows[i] for i in sorted(selected)]


def image_views(images, control):
    low = F.interpolate(images, size=(LOW, LOW), mode='bilinear',
                        align_corners=False, antialias=True)
    if not control:
        return images, low
    reconstructed = F.interpolate(low, size=(HIGH, HIGH), mode='bilinear', align_corners=False)
    return images, low, reconstructed


def align_patches(patches, side):
    if patches.shape[1] != side * side:
        raise ValueError('Patch grid does not match the input resolution')
    if side == GRID:
        return patches.contiguous()
    features = patches.transpose(1, 2).reshape(patches.shape[0], patches.shape[2], side, side)
    features = F.interpolate(features, size=(GRID, GRID), mode='bicubic',
                             align_corners=False, antialias=False)
    return features.flatten(2).transpose(1, 2).contiguous()


def extract_aligned(model, images, final_only):
    side = images.shape[-1] // PATCH
    encoder = getattr(model.model, 'model', model.model)
    config = model.model.config
    prefix = 1 + config.num_register_tokens
    states = []

    def capture(_module, _inputs, output):
        states.append((align_patches(output[:, prefix:].float(), side),
                       output[:, 0].float().clone()))

    handles = [] if final_only else [block.register_forward_hook(capture) for block in encoder.layer]
    try:
        patches, cls = model(images)
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != (0 if final_only else config.num_hidden_layers):
        raise RuntimeError('Unexpected number of DINOv3 block outputs')
    states.append((align_patches(patches, side), cls))
    return states


def gram_components(state):
    patches, cls = (F.normalize(tokens, dim=-1) for tokens in state)
    center = patches - patches.mean(1, keepdim=True)
    residual = patches - (patches * cls[:, None]).sum(-1, keepdim=True) * cls[:, None]
    residual = F.normalize(residual, dim=-1)
    return (patches, cls, patches @ patches.transpose(1, 2),
            center @ center.transpose(1, 2), residual @ residual.transpose(1, 2))


def compare(first, second):
    x, cls_x, gram_x, center_x, residual_x = first
    y, cls_y, gram_y, center_y, residual_y = second
    diff = gram_x - gram_y
    flat_x, flat_y = gram_x.flatten(1), gram_y.flatten(1)
    # Squared distances between unit vectors avoid cancellation for near-identical inputs.
    return torch.stack((
        diff.square().mean((1, 2)),
        diff.abs().mean((1, 2)),
        0.5 * (F.normalize(flat_x) - F.normalize(flat_y)).square().sum(1),
        1 - flat_y.norm(dim=1) / flat_x.norm(dim=1).clamp_min(1e-12),
        (center_x - center_y).square().mean((1, 2)),
        1 - F.cosine_similarity(center_x.flatten(1), center_y.flatten(1)),
        (residual_x - residual_y).square().mean((1, 2)),
        0.5 * (x - y).square().sum(-1).mean(1),
        (x - y).square().mean((1, 2)),
        0.5 * (cls_x - cls_y).square().sum(-1),
    ), dim=-1)


@torch.inference_mode()
def score_batch(model, images, control, final_only):
    paths = [extract_aligned(model, view, final_only) for view in image_views(images, control)]
    scores = []
    for states in zip(*paths):
        gram = [gram_components(state) for state in states]
        pairs = [(0, 1), (2, 1), (0, 2)] if control else [(0, 1)]
        scores.append(torch.stack([compare(gram[a], gram[b]) for a, b in pairs], dim=1))
    return torch.stack(scores, dim=2)


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as file:
        np.savez(file, **arrays)
    temporary.replace(path)


def completed_rows(data, row_count, config):
    expected_start = 0
    for path in sorted(data.glob('shard_*.npz')):
        end = min(expected_start + config['batch_size'], row_count)
        if expected_start == end or path.name != f'shard_{expected_start:06d}.npz':
            raise ValueError(f'Unexpected shard order at {path}')
        with np.load(path) as archive:
            if not np.array_equal(archive['indices'], np.arange(expected_start, end)):
                raise ValueError(f'Unexpected shard indices in {path}')
        expected_start = end
    return expected_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--output-root', type=Path, default=Path('results'))
    parser.add_argument('--manifest', type=Path, help='Existing GenImage manifest. Recommended for exact baseline matching.')
    parser.add_argument('--data-root', default='/data/AIGI/GenImage')
    parser.add_argument('--samples', default='all', help='Number per generator and label, or all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--backbone', choices=tuple(DINO_BACKBONES), default='vit-l')
    parser.add_argument('--jpeg-quality', type=int, choices=(85, 96))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--final-only', action='store_true')
    parser.add_argument('--no-control', action='store_true', help='Run the two-input main experiment only')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ('', '.', '..'):
        parser.error('Run name must be a single directory name')
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('Batch size must be positive and worker count nonnegative')
    try:
        samples = None if args.samples == 'all' else int(args.samples)
        if samples is not None and samples < 1:
            raise ValueError('Samples must be positive')
        if args.manifest:
            rows = subset_rows(read_image_manifest(args.manifest), samples, args.seed)
        else:
            rows = select_images(args.data_root, samples, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    data = args.output_root / args.name / 'data'
    blocks = {'vit-b': 12, 'vit-l': 24}[args.backbone]
    model_id, revision = DINO_BACKBONES[args.backbone]
    config = dict(schema=1, backbone=args.backbone, model_id=model_id, model_revision=revision,
                  batch_size=args.batch_size, jpeg_quality=args.jpeg_quality, seed=args.seed,
                  high_resolution=HIGH, low_resolution=LOW, patch_size=PATCH,
                  stages=['final_ln'] if args.final_only else [*[f'block_{i:02d}' for i in range(1, blocks + 1)], 'final_ln'],
                  comparisons=list(COMPARISONS[:1] if args.no_control else COMPARISONS), metrics=list(METRICS),
                  preprocess='EXIF, RGB, optional JPEG 4:2:0 at native size, bilinear 512, ImageNet normalization',
                  downsample='bilinear antialias', feature_downsample='bicubic, align_corners=False, antialias=False')
    if args.resume:
        if json.loads((data / 'config.json').read_text(encoding='utf-8')) != config:
            parser.error('Resume requires the same experiment configuration')
        if read_image_manifest(data / 'manifest.csv') != rows:
            parser.error('Resume requires the same image manifest')
    else:
        data.mkdir(parents=True, exist_ok=False)
        (data / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        with (data / 'manifest.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    start_index = completed_rows(data, len(rows), config)
    if start_index == len(rows):
        print(f'All {len(rows):,} images are already scored at {data}')
        return

    load_dotenv(Path(__file__).resolve().parent / '.env')
    model = Backbone(args.device, backbone=args.backbone)
    if (model.model.config.patch_size, model.model.config.num_hidden_layers) != (PATCH, blocks):
        raise RuntimeError('Unexpected DINOv3 architecture')
    loader = DataLoader(Subset(CrossResolutionImages(rows, args.jpeg_quality), range(start_index, len(rows))),
                        batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=torch.device(args.device).type == 'cuda')
    start = time.monotonic()
    last_print = start - 10
    for indices, images, native_sizes in loader:
        values = score_batch(model, images.to(args.device, dtype=torch.float32, non_blocking=True) / 255,
                             not args.no_control, args.final_only).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite scores at image {indices[0].item()}')
        atomic_npz(data / f'shard_{indices[0].item():06d}.npz', indices=indices.numpy(),
                   native_sizes=native_sizes.numpy(), scores=values)
        now = time.monotonic()
        done = indices[-1].item() + 1
        if now - last_print >= 10 or done == len(rows):
            rate = (done - start_index) / max(now - start, 1e-6)
            print(f'{done:,}/{len(rows):,} | {rate:.1f} img/s | ETA {(len(rows) - done) / rate / 60:.1f} min', flush=True)
            last_print = now


if __name__ == '__main__':
    main()
