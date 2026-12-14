import argparse
import os

import numpy as np
import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from avsrdiff.decoder import ContinuousVideoDecoder
from avsrdiff.flow import compute_flows
from avsrdiff.pipeline import AVSRDiffPipeline


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True, help='folder of LR frames or folder of sequences')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--scale', type=float, default=4.0)
    p.add_argument('--out_size', type=int, nargs=2, default=None, metavar=('H', 'W'), help='overrides --scale')
    p.add_argument('--model_path', default='ghyouk/AVSR-Diff', help='Hugging Face repo id or local folder')
    p.add_argument('--num_inference_steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tile_size', type=int, default=0)
    p.add_argument('--tile_overlap', type=int, default=32)
    p.add_argument('--latent_dir', default=None, help='save/load Stage-1 latents')
    return p.parse_args()


def list_sequences(input_dir):
    if any(f.endswith('.png') for f in os.listdir(input_dir)):
        return [input_dir]
    return [os.path.join(input_dir, d) for d in sorted(os.listdir(input_dir))
            if os.path.isdir(os.path.join(input_dir, d))]


@torch.no_grad()
def decode(decoder, vae, of_model, frames, latents, size, scale):
    device = vae.device
    lqs = [2.0 * f.unsqueeze(0).to(device) - 1.0 for f in frames]
    flows_forward, flows_backward = compute_flows(of_model, lqs, rescale_factor=4)
    feats = (vae.decoder.mid_block(vae.decoder.conv_in(z.to(device))) for z in latents)
    scale = torch.tensor([scale], device=device)
    feats = decoder.encode(feats, flows_forward, flows_backward, scale, offload=True)
    for lq, feat in zip(lqs, feats):
        out = (decoder.render(lq, feat.to(device), size) + 1.0) / 2.0
        yield (out[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def main():
    args = parse_args()
    device = torch.device('cuda')
    torch.manual_seed(args.seed)

    vae = AutoencoderKL.from_pretrained(args.model_path, subfolder='vae').to(device)
    of_model = raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()
    decoder_path = os.path.join(args.model_path, 'decoder.safetensors')
    if not os.path.exists(decoder_path):
        decoder_path = hf_hub_download(args.model_path, 'decoder.safetensors')
    decoder = ContinuousVideoDecoder()
    decoder.load_state_dict(load_file(decoder_path))
    decoder.to(device).eval()
    pipe = None

    for seq_dir in list_sequences(args.input_dir):
        seq = os.path.basename(os.path.normpath(seq_dir))
        names = sorted(f for f in os.listdir(seq_dir) if f.endswith('.png'))
        frames = [to_tensor(Image.open(os.path.join(seq_dir, n)).convert('RGB')) for n in names]
        h, w = frames[0].shape[-2:]
        size = tuple(args.out_size) if args.out_size else (round(h * args.scale), round(w * args.scale))
        scale = size[0] / h if args.out_size else args.scale

        latent_paths = [os.path.join(args.latent_dir or '', seq, n.replace('.png', '.pt')) for n in names]
        if args.latent_dir and all(os.path.exists(p) for p in latent_paths):
            latents = [torch.load(p) for p in latent_paths]
        else:
            if pipe is None:
                pipe = AVSRDiffPipeline.from_pretrained(args.model_path, device)
                pipe.enable_xformers_memory_efficient_attention()
            latents = pipe.tiled(frames, args.tile_size, args.tile_overlap,
                                 num_inference_steps=args.num_inference_steps)
            latents = [z.cpu() for z in latents]
            if args.latent_dir:
                os.makedirs(os.path.dirname(latent_paths[0]), exist_ok=True)
                for z, p in zip(latents, latent_paths):
                    torch.save(z, p)

        os.makedirs(os.path.join(args.output_dir, seq), exist_ok=True)
        outputs = decode(decoder, vae, of_model, frames, latents, size, scale)
        for name, img in tqdm(zip(names, outputs), total=len(names), desc=f'{seq} {h}x{w} -> {size[0]}x{size[1]}'):
            Image.fromarray(img).save(os.path.join(args.output_dir, seq, name))


if __name__ == '__main__':
    main()
