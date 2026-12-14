import torch.nn as nn
from torch.nn.utils import spectral_norm


class SpectralPatchGAN(nn.Module):
    def __init__(self, in_channels=3, num_feat=64):
        super().__init__()
        self.conv1 = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, num_feat, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block1 = nn.Sequential(
            spectral_norm(nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = nn.Sequential(
            spectral_norm(nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block3 = nn.Sequential(
            spectral_norm(nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block4 = nn.Sequential(
            spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv_out = spectral_norm(nn.Conv2d(num_feat * 8, 1, 3, 1, 1))

    def forward(self, x):
        feat1 = self.conv1(x)
        feat2 = self.block1(feat1)
        feat3 = self.block2(feat2)
        feat4 = self.block3(feat3)
        feat5 = self.block4(feat4)
        return self.conv_out(feat5), [feat1, feat2, feat3, feat4, feat5]
