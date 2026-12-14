import argparse
import json
import os

import numpy as np
import pyiqa
import torch
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output_dir', required=True)
    p.add_argument('--gt_dir', required=True)
    args = p.parse_args()

    device = torch.device('cuda')
    psnr = pyiqa.create_metric('psnr', device=device, data_range=1.0)
    ssim = StructuralSimilarityIndexMeasure(data_range=1).to(device)
    lpips = pyiqa.create_metric('lpips', device=device)
    dists = pyiqa.create_metric('dists', device=device)
    raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()

    def load(path):
        return to_tensor(Image.open(path).convert('RGB')).unsqueeze(0).to(device)

    results = {}
    seqs = sorted(d for d in os.listdir(args.output_dir) if os.path.isdir(os.path.join(args.output_dir, d)))
    for seq in tqdm(seqs):
        names = sorted(os.listdir(os.path.join(args.gt_dir, seq)))
        scores = {k: [] for k in ['PSNR', 'SSIM', 'LPIPS', 'DISTS', 'tLPIPS', 'tOF']}
        prev_sr = prev_gt = None
        for name in names:
            sr, gt = load(os.path.join(args.output_dir, seq, name)), load(os.path.join(args.gt_dir, seq, name))
            scores['PSNR'].append(psnr(sr, gt).item())
            scores['SSIM'].append(ssim(sr, gt).item())
            scores['LPIPS'].append(lpips(sr, gt).item())
            scores['DISTS'].append(dists(sr, gt).item())
            if prev_sr is not None:
                scores['tLPIPS'].append((lpips(prev_gt, gt) - lpips(prev_sr, sr)).abs().item())
                scores['tOF'].append((raft(sr, prev_sr)[-1] - raft(gt, prev_gt)[-1]).abs().mean().item())
            prev_sr, prev_gt = sr, gt
        results[seq] = {k: float(np.mean(v)) for k, v in scores.items()}
    results['Average'] = {k: float(np.mean([results[s][k] for s in seqs])) for k in results[seqs[0]]}

    for seq, r in results.items():
        print(f'{seq:8s} ' + '  '.join(f'{k} {v:.4f}' for k, v in r.items()))
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
