import json
import os

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from transformers import CLIPTextModel, CLIPTokenizer

from avsrdiff.controlnet import ControlNetTGFRModel
from avsrdiff.flow import flow_warp, get_flow, upsample_x4, warp_meet_in_the_middle
from avsrdiff.train_utils import get_dataloader, get_lr_scheduler, get_parser, get_weight_dtype, setup, train


def predict_x0(scheduler, v_pred, timesteps, sample):
    alpha_prod = scheduler.alphas_cumprod.to(sample.device, sample.dtype)[timesteps].view(-1, 1, 1, 1)
    return alpha_prod ** 0.5 * sample - (1 - alpha_prod) ** 0.5 * v_pred


def main():
    parser = get_parser()
    parser.add_argument('--controlnet_config', default='configs/controlnet.json')
    parser.add_argument('--lambda_gate', type=float, default=0.01)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--gradient_checkpointing', action='store_true')
    parser.add_argument('--enable_xformers_memory_efficient_attention', action='store_true')
    args = parser.parse_args()

    accelerator = setup(args)
    device, dtype = accelerator.device, get_weight_dtype(accelerator)

    model_path = args.pretrained_model_name_or_path
    tokenizer = CLIPTokenizer.from_pretrained(model_path, subfolder='tokenizer')
    text_encoder = CLIPTextModel.from_pretrained(model_path, subfolder='text_encoder')
    vae = AutoencoderKL.from_pretrained(model_path, subfolder='vae')
    unet = UNet2DConditionModel.from_pretrained(model_path, subfolder='unet')
    noise_scheduler = DDPMScheduler.from_pretrained(model_path, subfolder='scheduler')
    of_model = raft_large(weights=Raft_Large_Weights.DEFAULT)
    with open(args.controlnet_config) as f:
        controlnet = ControlNetTGFRModel.from_config(json.load(f))

    def save_model_hook(models, weights, output_dir):
        for model in models:
            model.save_pretrained(os.path.join(output_dir, 'controlnet'))
            weights.pop()

    def load_model_hook(models, input_dir):
        while models:
            model = models.pop()
            model.load_state_dict(ControlNetTGFRModel.from_pretrained(input_dir, subfolder='controlnet').state_dict())

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    for m in (vae, text_encoder, unet, of_model):
        m.requires_grad_(False).eval()
    controlnet.train()
    if args.enable_xformers_memory_efficient_attention:
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
    if args.gradient_checkpointing:
        controlnet.enable_gradient_checkpointing()

    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=args.learning_rate)
    dataloader = get_dataloader(args)
    lr_scheduler = get_lr_scheduler(args, optimizer, accelerator)
    controlnet, optimizer, dataloader, lr_scheduler = accelerator.prepare(controlnet, optimizer, dataloader,
                                                                          lr_scheduler)
    for m in (vae, text_encoder, unet, of_model):
        m.to(device, dtype=dtype)

    with torch.no_grad():
        ids = tokenizer([''] * args.train_batch_size, max_length=tokenizer.model_max_length, padding='max_length',
                        truncation=True, return_tensors='pt').input_ids
        prompt_embeds = text_encoder(ids.to(device))[0]

    def train_step(batch):
        lq, gt = 2 * batch['lq'] - 1, 2 * batch['gt'] - 1
        b, t = lq.shape[:2]
        flip = torch.rand(b, device=lq.device) < 0.5
        lq[flip], gt[flip] = lq[flip].flip(1), gt[flip].flip(1)

        with torch.no_grad():
            latents = vae.encode(gt.flatten(0, 1).to(dtype)).latent_dist.sample() * vae.config.scaling_factor
            latents = latents.unflatten(0, (b, t))
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (b,), device=device)
            noisy_latents = noise_scheduler.add_noise(latents.flatten(0, 1), noise.flatten(0, 1),
                                                      timesteps.repeat_interleave(t)).unflatten(0, (b, t))
            target = noise_scheduler.get_velocity(latents.flatten(0, 1), noise.flatten(0, 1),
                                                  timesteps.repeat_interleave(t)).unflatten(0, (b, t))
            unet_inputs = [torch.cat([noisy_latents[:, i], lq[:, i]], dim=1) for i in range(t)]

        loss, past_features = 0, None
        for i in range(1, t):
            with torch.no_grad():
                flow = get_flow(of_model, upsample_x4(lq[:, i]), upsample_x4(lq[:, i - 1]))
                v_prev = unet(unet_inputs[i - 1], timesteps, prompt_embeds).sample
                x0_prev = predict_x0(noise_scheduler, v_prev, timesteps, noisy_latents[:, i - 1])
                x0_prev = vae.decode(x0_prev / vae.config.scaling_factor).sample
                cond = flow_warp(x0_prev, flow, padding_mode='border').to(dtype)
            if past_features is not None:
                past_features = ([warp_meet_in_the_middle(f, flow) for f in past_features[0]],
                                 warp_meet_in_the_middle(past_features[1], flow))
            (down_res, mid_res), gates = controlnet(unet_inputs[i], timesteps, prompt_embeds, cond,
                                                    past_features=past_features)
            past_features = (down_res, mid_res)
            pred = unet(unet_inputs[i], timesteps, prompt_embeds,
                        down_block_additional_residuals=[r.to(dtype) for r in down_res],
                        mid_block_additional_residual=mid_res.to(dtype)).sample
            loss = loss + F.mse_loss(pred.float(), target[:, i].float())
            if gates:
                loss = loss + args.lambda_gate * torch.cat([g.flatten() for g in gates]).mean()
        loss = loss / (t - 1)

        accelerator.backward(loss)
        if accelerator.sync_gradients:
            accelerator.clip_grad_norm_(controlnet.parameters(), args.max_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        return {'loss': loss.item(), 'lr': lr_scheduler.get_last_lr()[0]}

    train(args, accelerator, controlnet, dataloader, train_step)
    if accelerator.is_main_process:
        accelerator.unwrap_model(controlnet).save_pretrained(os.path.join(args.output_dir, 'controlnet'))
    accelerator.end_training()


if __name__ == '__main__':
    main()
