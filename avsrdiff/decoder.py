import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow import flow_warp
from .tgfr import GatedDCNFusion, ResBlock


def make_coord(shape, flatten=True):
    seqs = []
    for n in shape:
        r = 1 / n
        seqs.append(-1 + r + (2 * r) * torch.arange(n).float())
    coord = torch.stack(torch.meshgrid(*seqs, indexing='ij'), dim=-1)
    return coord.view(-1, 2) if flatten else coord


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, x):
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=x.device) * -(math.log(self.max_period) / (half - 1)))
        emb = x[:, None] * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


def scale_embedding(out_dim, embed_dim=256):
    return nn.Sequential(SinusoidalEmbedding(embed_dim), nn.Linear(embed_dim, embed_dim), nn.SiLU(),
                         nn.Linear(embed_dim, out_dim))


class ScaleAwareModulation(nn.Module):
    def __init__(self, in_channels=512, out_channels=64):
        super().__init__()
        self.scale_embed = scale_embedding(out_channels * 2)
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.GroupNorm(32, out_channels)
        nn.init.zeros_(self.scale_embed[-1].weight)
        nn.init.zeros_(self.scale_embed[-1].bias)

    def forward(self, x, scale):
        gamma, beta = self.scale_embed(scale)[:, :, None, None].chunk(2, dim=1)
        return self.norm(self.conv(x)) * (1 + gamma) + beta


class SAFR(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale_embed = scale_embedding(dim)
        self.conv_real = nn.Conv2d(dim, dim, 1, bias=False)
        self.conv_imag = nn.Conv2d(dim, dim, 1, bias=False)
        self.bias_real = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.bias_imag = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.project = nn.Sequential(nn.Conv2d(dim, dim, 3, 1, 1), nn.SiLU(), nn.Conv2d(dim, dim, 3, 1, 1))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, x, scale):
        b, c, h, w = x.shape
        x_fft = torch.fft.rfft2(x, norm='backward')
        real = self.conv_real(x_fft.real) - self.conv_imag(x_fft.imag) + self.bias_real
        imag = self.conv_real(x_fft.imag) + self.conv_imag(x_fft.real) + self.bias_imag
        gate = self.scale_embed(scale).view(b, c, 1, 1).to(torch.complex64)
        x_fft = torch.complex(real, imag) * gate
        return x + self.project(torch.fft.irfft2(x_fft, s=(h, w), norm='backward'))


class LIIFHead(nn.Module):
    def __init__(self, dim=64, hidden=256, depth=4):
        super().__init__()
        layers, in_dim = [], dim + 4
        for _ in range(depth):
            layers += [nn.Linear(in_dim, hidden), nn.ReLU()]
            in_dim = hidden
        self.imnet = nn.Sequential(*layers, nn.Linear(in_dim, 3))
        for m in self.imnet:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feat, coord, cell):
        b, _, h, w = feat.shape
        q = coord.shape[1]
        feat_coord = make_coord((h, w), flatten=False).to(feat.device).permute(2, 0, 1).unsqueeze(0).expand(b, 2, h, w)
        rel_cell = cell.clone()
        rel_cell[:, :, 0] *= h
        rel_cell[:, :, 1] *= w

        preds, areas = [], []
        for vx in (-1, 1):
            for vy in (-1, 1):
                coord_ = coord.clone()
                coord_[:, :, 0] += vx / h + 1e-6
                coord_[:, :, 1] += vy / w + 1e-6
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                grid = coord_.flip(-1).unsqueeze(1)
                q_feat = F.grid_sample(feat, grid, mode='nearest', align_corners=False)[:, :, 0].permute(0, 2, 1)
                q_coord = F.grid_sample(feat_coord, grid, mode='nearest', align_corners=False)[:, :, 0].permute(0, 2, 1)
                rel_coord = coord - q_coord
                rel_coord[:, :, 0] *= h
                rel_coord[:, :, 1] *= w
                inp = torch.cat([q_feat, rel_coord, rel_cell], dim=-1)
                preds.append(self.imnet(inp.view(b * q, -1)).view(b, q, -1))
                areas.append(torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1]) + 1e-9)

        tot_area = torch.stack(areas).sum(dim=0)
        return sum(pred * (area / tot_area).unsqueeze(-1) for pred, area in zip(preds, areas[::-1]))


class ContinuousVideoDecoder(nn.Module):
    def __init__(self, in_dim=512, dim=64, num_blocks=2, max_scale=4.0):
        super().__init__()
        self.num_blocks = num_blocks
        self.max_scale = max_scale
        self.adapter = ScaleAwareModulation(in_dim, dim)
        self.forward_fusion = nn.ModuleList([GatedDCNFusion(dim) for _ in range(num_blocks)])
        self.backward_fusion = nn.ModuleList([GatedDCNFusion(dim) for _ in range(num_blocks)])
        self.refinement = nn.ModuleList([ResBlock(dim) for _ in range(2 * num_blocks)])
        self.freq_refinement = SAFR(dim)
        self.upscaler = LIIFHead(dim)

    def propagate(self, feats, flows, fusion, refine, store):
        device = self.adapter.conv.weight.device
        hidden = feats[0].to(device)
        out = [store(hidden)]
        for t in range(1, len(feats)):
            warped = flow_warp(hidden, flows[t - 1].to(device), padding_mode='border')
            hidden, _ = fusion(feats[t].to(device), refine(warped))
            out.append(store(hidden))
        return out

    def encode(self, feats, flows_forward, flows_backward, scale, offload=False):
        device = self.adapter.conv.weight.device
        store = (lambda x: x.cpu()) if offload else (lambda x: x)
        scale = scale.clamp(max=self.max_scale)
        x = [store(self.adapter(f.to(device), scale)) for f in feats]
        for i in range(self.num_blocks):
            x = self.propagate(x, flows_forward, self.forward_fusion[i], self.refinement[2 * i], store)
            x = self.propagate(x[::-1], flows_backward[::-1], self.backward_fusion[i], self.refinement[2 * i + 1],
                               store)[::-1]
        return [store(self.freq_refinement(f.to(device), scale)) for f in x]

    def decode(self, lq, feat, coord, cell):
        lr = F.grid_sample(lq, coord.flip(-1).unsqueeze(1), mode='bilinear', padding_mode='border',
                           align_corners=False)
        return self.upscaler(feat, coord, cell) + lr[:, :, 0].permute(0, 2, 1)

    def forward(self, lqs, feats, flows_forward, flows_backward, coord, cell, scale):
        feats = self.encode(feats.unbind(1), flows_forward, flows_backward, scale)
        return torch.stack([self.decode(lqs[:, t], f, coord, cell) for t, f in enumerate(feats)], dim=1)

    @torch.no_grad()
    def render(self, lq, feat, size, chunk_size=30000):
        h, w = size
        coord = make_coord((h, w)).unsqueeze(0).to(feat.device)
        cell = torch.tensor([2 / h, 2 / w], device=feat.device).view(1, 1, 2).expand_as(coord)
        out = [self.decode(lq, feat, coord[:, i:i + chunk_size], cell[:, i:i + chunk_size]).cpu()
               for i in range(0, coord.shape[1], chunk_size)]
        return torch.cat(out, dim=1).view(1, h, w, 3).permute(0, 3, 1, 2).clamp(-1, 1)
