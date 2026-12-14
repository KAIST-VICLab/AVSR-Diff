import os

import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from safetensors.torch import load_file, save_file
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from avsrdiff.decoder import ContinuousVideoDecoder
from avsrdiff.discriminator import SpectralPatchGAN
from avsrdiff.flow import compute_flows
from avsrdiff.train_utils import get_dataloader, get_lr_scheduler, get_parser, get_weight_dtype, setup, train


def main():
    parser = get_parser()
    parser.add_argument('--patch_size', type=int, default=96)
    parser.add_argument('--min_scale', type=float, default=1.1)
    parser.add_argument('--max_scale', type=float, default=4.0)
    parser.add_argument('--gan', action='store_true', help='phase 2: adversarial fine-tuning')
    parser.add_argument('--pretrained_decoder_path', default=None)
    parser.add_argument('--gan_weight', type=float, default=0.05)
    parser.add_argument('--fm_weight', type=float, default=1.0)
    args = parser.parse_args()

    accelerator = setup(args)
    device, dtype = accelerator.device, get_weight_dtype(accelerator)

    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder='vae')
    of_model = raft_large(weights=Raft_Large_Weights.DEFAULT)
    lpips_fn = lpips.LPIPS(net='vgg')
    for m in (vae, of_model, lpips_fn):
        m.requires_grad_(False).eval()

    decoder = ContinuousVideoDecoder()
    if args.pretrained_decoder_path:
        decoder.load_state_dict(load_file(args.pretrained_decoder_path))
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.learning_rate)
    dataloader = get_dataloader(args)
    lr_scheduler = get_lr_scheduler(args, optimizer, accelerator)
    decoder, optimizer, dataloader, lr_scheduler = accelerator.prepare(decoder, optimizer, dataloader, lr_scheduler)
    if args.gan:
        discriminator = SpectralPatchGAN()
        optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=args.learning_rate)
        discriminator, optimizer_d = accelerator.prepare(discriminator, optimizer_d)
        bce = nn.BCEWithLogitsLoss()
    vae.to(device, dtype=dtype)
    of_model.to(device, dtype=dtype)
    lpips_fn.to(device)

    def random_patches(gt, feat_size):
        b, t, _, h_hr, _ = gt.shape
        p = args.patch_size
        s = (torch.randint(round(args.min_scale * 10), round(args.max_scale * 10) + 1, (1,), device=device).float()
             / 10.0).item()
        h, w = int(round(feat_size[0] * s)), int(round(feat_size[1] * s))
        if h < h_hr:
            gt = F.interpolate(gt.flatten(0, 1), size=(h, w), mode='bicubic', antialias=True).clamp(-1, 1)
            gt = gt.unflatten(0, (b, t))
        top = torch.randint(0, max(0, h - p) + 1, (b,), device=device)
        left = torch.randint(0, max(0, w - p) + 1, (b,), device=device)
        gt_patches = torch.stack([gt[i, :, :, top[i]:top[i] + p, left[i]:left[i] + p] for i in range(b)])
        grid = torch.arange(p, device=device).float()
        coords = torch.stack([torch.stack(torch.meshgrid((grid + top[i] + 0.5) / h * 2 - 1,
                                                         (grid + left[i] + 0.5) / w * 2 - 1, indexing='ij'), dim=-1)
                              for i in range(b)]).view(b, -1, 2)
        cell = torch.tensor([2.0 / h, 2.0 / w], device=device).view(1, 1, 2).repeat(b, coords.shape[1], 1)
        return gt_patches, coords, cell, torch.ones(b, device=device) * s

    def train_step(batch):
        lq, gt = 2.0 * batch['lq'].to(dtype) - 1.0, 2.0 * batch['gt'].to(dtype) - 1.0
        b, t = lq.shape[:2]
        p = args.patch_size

        with torch.no_grad():
            flows_forward, flows_backward = compute_flows(of_model, lq.unbind(1), rescale_factor=4)
            latents = vae.encode(gt.flatten(0, 1)).latent_dist.sample() * vae.config.scaling_factor
            feats = vae.decoder.mid_block(vae.decoder.conv_in(latents)).unflatten(0, (b, t))

        gt_patches, coords, cell, scale = random_patches(gt, feats.shape[-2:])
        pred = decoder(lq, feats, flows_forward, flows_backward, coords, cell, scale)
        pred = pred.view(b, t, p, p, 3).permute(0, 1, 4, 2, 3)
        fake, real = pred.reshape(-1, 3, p, p), gt_patches.reshape(-1, 3, p, p)
        loss_l1 = F.l1_loss(pred, gt_patches)
        loss_lpips = lpips_fn(fake, real).mean()
        logs = {'l1': loss_l1.item(), 'lpips': loss_lpips.item()}

        if args.gan:
            optimizer_d.zero_grad()
            d_real, _ = discriminator(real)
            d_fake, _ = discriminator(fake.detach())
            loss_d = (bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))) * 0.5
            accelerator.backward(loss_d)
            optimizer_d.step()

            optimizer.zero_grad()
            g_fake, fake_feats = discriminator(fake)
            with torch.no_grad():
                _, real_feats = discriminator(real)
            loss_gan = bce(g_fake, torch.ones_like(g_fake))
            loss_fm = sum(F.l1_loss(f, r) for f, r in zip(fake_feats, real_feats))
            loss = loss_l1 + loss_lpips + args.gan_weight * loss_gan + args.fm_weight * loss_fm
            logs.update(gan=loss_gan.item(), fm=loss_fm.item(), d=loss_d.item())
        else:
            loss = loss_l1 + loss_lpips

        accelerator.backward(loss)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        return {**logs, 'loss': loss.item(), 'lr': lr_scheduler.get_last_lr()[0]}

    train(args, accelerator, decoder, dataloader, train_step)
    if accelerator.is_main_process:
        save_file(accelerator.unwrap_model(decoder).state_dict(), os.path.join(args.output_dir, 'decoder.safetensors'))
    accelerator.end_training()


if __name__ == '__main__':
    main()
