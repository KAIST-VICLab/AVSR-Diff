import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.utils.torch_utils import randn_tensor
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from .controlnet import ControlNetTGFRModel
from .flow import compute_flows, flow_warp, warp_meet_in_the_middle


class AVSRDiffPipeline:
    def __init__(self, vae, text_encoder, tokenizer, unet, controlnet, scheduler, of_model):
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.unet = unet
        self.controlnet = controlnet
        self.scheduler = scheduler
        self.of_model = of_model

    @classmethod
    def from_pretrained(cls, model_path, device='cuda'):
        pipe = cls(
            vae=AutoencoderKL.from_pretrained(model_path, subfolder='vae'),
            text_encoder=CLIPTextModel.from_pretrained(model_path, subfolder='text_encoder'),
            tokenizer=CLIPTokenizer.from_pretrained(model_path, subfolder='tokenizer'),
            unet=UNet2DConditionModel.from_pretrained(model_path, subfolder='unet'),
            controlnet=ControlNetTGFRModel.from_pretrained(model_path, subfolder='controlnet'),
            scheduler=DDPMScheduler.from_pretrained(model_path, subfolder='scheduler'),
            of_model=raft_large(weights=Raft_Large_Weights.DEFAULT),
        )
        for m in (pipe.vae, pipe.text_encoder, pipe.unet, pipe.controlnet, pipe.of_model):
            m.to(device).eval().requires_grad_(False)
        return pipe

    @property
    def device(self):
        return self.unet.device

    def enable_xformers_memory_efficient_attention(self):
        self.unet.enable_xformers_memory_efficient_attention()
        self.controlnet.enable_xformers_memory_efficient_attention()

    @torch.no_grad()
    def encode_prompt(self, prompt=''):
        ids = self.tokenizer(prompt, padding='max_length', max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors='pt').input_ids
        return self.text_encoder(ids.to(self.device))[0]

    @torch.no_grad()
    def __call__(self, frames, num_inference_steps=50, generator=None):
        device = self.device
        prompt_embeds = self.encode_prompt()
        images = [2.0 * f.reshape(1, *f.shape[-3:]).to(device) - 1.0 for f in frames]
        h, w = images[0].shape[-2:]

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        latents = [randn_tensor((1, 4, h, w), generator=generator, device=device) * self.scheduler.init_noise_sigma
                   for _ in images]
        forward_flows, backward_flows = compute_flows(self.of_model, images)
        backward_flows.reverse()

        reverse = False
        for t in tqdm(self.scheduler.timesteps):
            flows = backward_flows if reverse else forward_flows
            past_features = None
            for n in range(len(images)):
                unet_input = torch.cat([latents[n], images[n]], dim=1)
                down_res = mid_res = None
                if n > 0:
                    x0_rgb = self.vae.decode(x0 / self.vae.config.scaling_factor).sample
                    cond = flow_warp(x0_rgb, flows[n - 1], padding_mode='border')
                    if past_features is not None:
                        past_features = ([warp_meet_in_the_middle(f, flows[n - 1]) for f in past_features[0]],
                                         warp_meet_in_the_middle(past_features[1], flows[n - 1]))
                    (down_res, mid_res), _ = self.controlnet(unet_input, t, prompt_embeds, cond,
                                                             past_features=past_features)
                    past_features = (down_res, mid_res)
                pred = self.unet(unet_input, t, prompt_embeds, down_block_additional_residuals=down_res,
                                 mid_block_additional_residual=mid_res).sample
                out = self.scheduler.step(pred, t, latents[n], generator=generator)
                latents[n], x0 = out.prev_sample, out.pred_original_sample
            images.reverse()
            latents.reverse()
            reverse = not reverse

        return latents[::-1] if reverse else latents

    @torch.no_grad()
    def tiled(self, frames, tile_size=256, tile_overlap=32, **kwargs):
        h, w = frames[0].shape[-2:]
        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            return self(frames, **kwargs)

        stride = tile_size - tile_overlap
        ys = sorted(set(list(range(0, h - tile_size, stride)) + [max(0, h - tile_size)]))
        xs = sorted(set(list(range(0, w - tile_size, stride)) + [max(0, w - tile_size)]))
        latents = torch.zeros(len(frames), 4, h, w)
        count = torch.zeros(1, 1, h, w)
        for y in ys:
            for x in xs:
                tile = self([f[..., y:y + tile_size, x:x + tile_size] for f in frames], **kwargs)
                th, tw = tile[0].shape[-2:]
                for i, lat in enumerate(tile):
                    latents[i, :, y:y + th, x:x + tw] += lat[0].cpu()
                count[:, :, y:y + th, x:x + tw] += 1
        latents /= count
        return [latents[i:i + 1] for i in range(len(frames))]
