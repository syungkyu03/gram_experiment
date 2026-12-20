"""GenImage residual experiment with the pretrained RGB FFDNet denoiser."""

import torch
from torch import nn
from torch.nn import functional as F

from experiment_vae import main as run_experiment


MODEL_ID = 'cszn/KAIR/ffdnet_color.pth'
REVISION = 'v1.0'
WEIGHTS_URL = 'https://github.com/cszn/KAIR/releases/download/v1.0/ffdnet_color.pth'


class FFDNet(nn.Module):
    """RGB architecture matching the official KAIR color checkpoint.

    Reference: https://github.com/cszn/KAIR/blob/master/models/network_ffdnet.py
    """

    def __init__(self):
        super().__init__()
        # 12 convolutions, 96 feature channels, 2x pixel unshuffle/shuffle.
        layers = [nn.Conv2d(13, 96, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(10):
            layers.extend((nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(inplace=True)))
        layers.append(nn.Conv2d(96, 12, 3, padding=1))
        self.model = nn.Sequential(*layers)

    def forward(self, x, sigma):
        height, width = x.shape[-2:]
        x = F.pad(x, (0, width % 2, 0, height % 2), mode='replicate')
        x = F.pixel_unshuffle(x, 2)
        noise_map = sigma.expand(x.shape[0], 1, *x.shape[-2:])
        restored = F.pixel_shuffle(self.model(torch.cat((x, noise_map), dim=1)), 2)
        return restored[..., :height, :width]


def load_model(config, device):
    if (config['model_id'], config['revision']) != (MODEL_ID, REVISION):
        raise ValueError('Use the official KAIR ffdnet_color.pth, release v1.0')
    model = FFDNet()
    state = torch.hub.load_state_dict_from_url(
        WEIGHTS_URL, map_location='cpu', weights_only=True, progress=True)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device=device, dtype=torch.float32)


@torch.inference_mode()
def reconstruct(model, x, sigma):
    # FFDNet directly estimates the clean RGB image. The noise map uses [0,1]
    # intensity units, and the official non-clipped checkpoint supports AWGN.
    noise_map = x.new_full((x.shape[0], 1, 1, 1), sigma)
    return model(x, noise_map).float()


def main():
    run_experiment(model_kind='ffdnet', model_loader=load_model, restore=reconstruct)


if __name__ == '__main__':
    main()
