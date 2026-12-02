import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import gaussian_blur

from backbone import Backbone
from dataset import Images, MANIFEST_FIELDS, read_image_manifest, select_images
from metrics import gram_distances, upper_gram
from transforms import haar_attenuate, rigid_transform


VIEWS = ('rigid_noise', 'gaussian_blur', 'down_up', 'wavelet')
ORIGINAL_METRICS = frozenset(('gram_norm', 'depth_original', 'block_original', 'hist_original',
                              'map_cls_step_original', 'map_patch_step_original'))


def extract(model, images):
    states = []
    encoder = getattr(model.model, 'model', model.model)
    handles = [block.register_forward_hook(lambda module, inputs, output: states.append(output.clone()))
               for block in encoder.layer]
    try:
        patches, final_cls = model.forward_normalized(images)
    finally:
        for handle in handles:
            handle.remove()
    prefix = 1 + model.model.config.num_register_tokens
    if len(states) != model.model.config.num_hidden_layers:
        raise RuntimeError('Unexpected number of block outputs')
    states = torch.stack(states, dim=1).float()
    if states.shape[2] - prefix != patches.shape[1]:
        raise RuntimeError('Unexpected patch count')
    cls = F.normalize(states[:, :, 0], dim=-1)
    tokens = F.normalize(states[:, :, prefix:], dim=-1)
    return cls, tokens, F.normalize(final_cls, dim=-1)


def representations(cls, tokens):
    batch, layers, count, _ = tokens.shape
    indices = torch.triu_indices(count, count, 1, device=tokens.device)
    grams = []
    for layer in range(layers):
        matrix = tokens[:, layer] @ tokens[:, layer].transpose(-1, -2)
        grams.append(matrix[:, indices[0], indices[1]])
    grams = torch.stack(grams, dim=1)
    maps = torch.einsum('bid,bjpd->bijp', cls, tokens)
    return grams, maps


def compare(base, changed):
    cls, tokens, final = base
    other_cls, other_tokens, other_final = changed
    gram, maps = representations(cls, tokens)
    other_gram, other_maps = representations(other_cls, other_tokens)
    gram_cos, gram_l1 = gram_distances(gram, other_gram)
    diff = other_gram - gram
    gram_rmse = diff.square().mean(-1).sqrt()
    norm_drop = 1 - other_gram.norm(dim=-1) / gram.norm(dim=-1).clamp_min(1e-12)
    map_diff = other_maps - maps
    map_rmse = map_diff.square().mean(-1).sqrt()
    map_cos = 1 - F.cosine_similarity(maps, other_maps, dim=-1, eps=1e-12)
    centered = maps - maps.mean(-1, keepdim=True)
    centered_other = other_maps - other_maps.mean(-1, keepdim=True)
    map_centered = 1 - F.cosine_similarity(centered, centered_other, dim=-1, eps=1e-12)
    normalized = F.normalize(gram, dim=-1)
    changed_normalized = F.normalize(other_gram, dim=-1)
    depth = normalized @ normalized.transpose(-1, -2)
    other_depth = changed_normalized @ changed_normalized.transpose(-1, -2)
    block_gram = upper_gram(cls)
    other_block_gram = upper_gram(other_cls)
    block_cos, block_l1 = gram_distances(block_gram, other_block_gram)
    def histogram(values, low, high):
        bins = ((values.clamp(low, high) - low) * (32 / (high - low))).long().clamp(max=31)
        flat = bins.reshape(-1, bins.shape[-1])
        offsets = torch.arange(flat.shape[0], device=flat.device)[:, None] * 32
        return torch.bincount((flat + offsets).flatten(), minlength=flat.shape[0] * 32).reshape(*bins.shape[:-1], 32).int()
    return dict(gram_cos=gram_cos, gram_l1=gram_l1, gram_rmse=gram_rmse,
                gram_norm_drop=norm_drop, gram_norm=gram.norm(dim=-1),
                cls_change=1-(cls*other_cls).sum(-1),
                final_cls=1-(final*other_final).sum(-1),
                block_gram_cos=block_cos, block_gram_l1=block_l1,
                block_gram_norm_drop=1-other_block_gram.norm(dim=-1)/block_gram.norm(dim=-1).clamp_min(1e-12),
                map_rmse=map_rmse, map_cos=map_cos, map_centered=map_centered,
                depth_original=depth, depth_changed=other_depth,
                block_original=block_gram, block_changed=other_block_gram,
                map_cls_step_original=1-F.cosine_similarity(maps[:, 1:], maps[:, :-1], dim=-1, eps=1e-12),
                map_cls_step_changed=1-F.cosine_similarity(other_maps[:, 1:], other_maps[:, :-1], dim=-1, eps=1e-12),
                map_patch_step_original=1-F.cosine_similarity(maps[:, :, 1:], maps[:, :, :-1], dim=-1, eps=1e-12),
                map_patch_step_changed=1-F.cosine_similarity(other_maps[:, :, 1:], other_maps[:, :, :-1], dim=-1, eps=1e-12),
                hist_original=histogram(gram, -1, 1), hist_changed=histogram(other_gram, -1, 1),
                hist_delta=histogram(diff, -2, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--data-root', default='/data/AIGI/GenImage')
    parser.add_argument('--samples', default='all')
    parser.add_argument('--size', type=int, choices=(224, 512), default=512)
    parser.add_argument('--backbone', choices=('vit-b', 'vit-l'), default='vit-l')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ('.', '..') or args.batch_size < 1:
        parser.error('Invalid name or batch size')
    rows = read_image_manifest(args.manifest) if args.manifest else select_images(
        args.data_root, None if args.samples == 'all' else int(args.samples), args.seed)
    output = Path('results') / args.name
    data = output / 'data'
    if args.resume:
        if not (data / 'config.json').is_file():
            parser.error('Cannot resume without data/config.json')
        prior = json.loads((data / 'config.json').read_text(encoding='utf-8'))
        if prior.get('storage_schema') != 2:
            parser.error('Resume requires storage schema 2; finish the older run with its original code')
        for key in ('size', 'backbone', 'seed', 'batch_size'):
            if prior[key] != getattr(args, key):
                parser.error(f'Resume requires matching {key}')
        if rows != read_image_manifest(data / 'manifest.csv'):
            parser.error('Resume requires matching manifest')
    else:
        data.mkdir(parents=True, exist_ok=False)
    load_dotenv(Path(__file__).resolve().parent / '.env')
    model = Backbone(args.device, backbone=args.backbone)
    config = dict(vars(args), views=VIEWS, model_id=model.model_id, model_revision=model.revision, storage_schema=2,
                  resize='bilinear', wavelet_strength=0.5, noise_std=0.05,
                  blur_sigma=args.size / 224, down_up_scale=0.75)
    if not args.resume:
        (data / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        with (data / 'manifest.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    loader = DataLoader(Images(rows, args.size, resample=Image.Resampling.BILINEAR),
                        batch_size=args.batch_size, num_workers=args.num_workers)
    start = time.monotonic()
    with torch.inference_mode():
        for indices, images, _ in loader:
            target = data / f'shard_{indices[0].item():06d}.npz'
            if args.resume and target.exists():
                with np.load(target) as shard:
                    if not np.array_equal(shard['indices'], indices.numpy()):
                        raise ValueError(f'Unexpected indices in {target}')
                continue
            batch_rows = [rows[i] for i in indices.tolist()]
            images = images.to(args.device)
            normalized = (images - model.mean) / model.std
            original = extract(model, normalized)
            results = {}
            for view in VIEWS:
                if view == 'rigid_noise':
                    altered, _ = rigid_transform(normalized, batch_rows, view, args.seed, 0.05, 1.0)
                else:
                    if view == 'gaussian_blur':
                        sigma = args.size / 224
                        kernel = 2 * math.ceil(3 * sigma) + 1
                        transformed = gaussian_blur(images, [kernel, kernel], [sigma, sigma])
                    elif view == 'down_up':
                        small = round(args.size * 0.75)
                        transformed = F.interpolate(images, size=(small, small), mode='bilinear', align_corners=False, antialias=True)
                        transformed = F.interpolate(transformed, size=(args.size, args.size), mode='bilinear', align_corners=False, antialias=True)
                    else:
                        transformed = haar_attenuate(images, 0.5).clamp(0, 1)
                    altered = (transformed - model.mean) / model.std
                scores = compare(original, extract(model, altered))
                for key, value in scores.items():
                    if key in ORIGINAL_METRICS:
                        if view == VIEWS[0]:
                            results[f'original__{key}'] = value.cpu().numpy()
                    else:
                        results[f'{view}__{key}'] = value.cpu().numpy()
            results['indices'] = indices.numpy()
            temporary = target.with_suffix('.partial')
            save_start = time.monotonic()
            with temporary.open('wb') as file:
                np.savez(file, **results)
            temporary.replace(target)
            save_seconds = time.monotonic() - save_start
            done = indices[-1].item() + 1
            elapsed = time.monotonic() - start
            print(f'{done}/{len(rows)} images | save {save_seconds:.2f} s | elapsed {elapsed/60:.1f} min | ETA {elapsed/done*(len(rows)-done)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
