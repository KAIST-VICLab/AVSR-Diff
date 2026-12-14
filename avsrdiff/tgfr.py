import torch
import torch.nn as nn
import torchvision


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        nn.init.zeros_(self.block[-1].weight)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self, x):
        return x + self.block(x)


class GatedDCNFusion(nn.Module):
    def __init__(self, channels, max_residue_magnitude=10):
        super().__init__()
        self.max_residue_magnitude = max_residue_magnitude
        self.offset_mask_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, 27, 3, 1, 1),
        )
        self.dcn_weight = nn.Parameter(torch.empty(channels, channels, 3, 3))
        self.dcn_bias = nn.Parameter(torch.zeros(channels))
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, 1, 1),
        )
        nn.init.kaiming_uniform_(self.dcn_weight, nonlinearity='leaky_relu')
        nn.init.zeros_(self.offset_mask_conv[-1].weight)
        nn.init.zeros_(self.offset_mask_conv[-1].bias)
        nn.init.zeros_(self.gate_conv[-1].weight)
        nn.init.constant_(self.gate_conv[-1].bias, -2.0)

    def forward(self, current, propagated):
        o1, o2, mask = torch.chunk(self.offset_mask_conv(torch.cat([current, propagated], 1)), 3, dim=1)
        offset = self.max_residue_magnitude * torch.tanh(torch.cat([o1, o2], 1))
        aligned = torchvision.ops.deform_conv2d(propagated, offset, self.dcn_weight, self.dcn_bias, padding=1,
                                                mask=torch.sigmoid(mask))
        gate = torch.sigmoid(self.gate_conv(torch.cat([current, aligned, torch.abs(current - aligned)], 1)))
        return current + gate * aligned, gate
