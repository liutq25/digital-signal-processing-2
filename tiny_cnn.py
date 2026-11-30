"""Small noise-conditioned residual CNN trained locally for this course project."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from pathlib import Path
import numpy as np
import torch
from torch import nn
from restoration import ROOT, estimate_sigma


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, padding_mode='replicate'),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(channels, channels, 3, padding=1, padding_mode='replicate'))
    def forward(self, image):
        return image+.1*self.layers(image)


class CourseCNN(nn.Module):
    def __init__(self, channels=32, blocks=3):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(4, channels, 3, padding=1, padding_mode='replicate'), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.tail = nn.Conv2d(channels, 3, 3, padding=1, padding_mode='replicate')
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)
    def forward(self, image):
        return image[:, :3]-self.tail(self.body(self.head(image)))


class CourseRestorer:
    def __init__(self, weights=None, threads=4):
        torch.set_num_threads(threads)
        path = Path(weights) if weights else ROOT/'results/checkpoints/course_cnn.pth'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.model = CourseCNN(**checkpoint['architecture'])
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval().requires_grad_(False)
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def denoise(self, image, sigma=None):
        image = np.asarray(image, dtype='float32')
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1 or not np.isfinite(image).all():
            raise ValueError('Expected nonempty finite HWC RGB image')
        level = estimate_sigma(image) if sigma is None else float(sigma)
        if not np.isfinite(level) or not 0 <= level <= 1:
            raise ValueError('sigma must be in [0,1]')
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None]
        tensor = torch.cat((tensor, torch.full_like(tensor[:, :1], level)), dim=1)
        return self.model(tensor)[0].permute(1, 2, 0).numpy().clip(0, 1)
