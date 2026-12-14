import inspect

import torch.nn as nn
from diffusers import ControlNetModel

from .tgfr import GatedDCNFusion, ResBlock


class ControlNetTGFRModel(ControlNetModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.config
        channels = [cfg.block_out_channels[0]]
        for i, ch in enumerate(cfg.block_out_channels):
            has_downsampler = i < len(cfg.block_out_channels) - 1
            channels += [ch] * (cfg.layers_per_block + has_downsampler)
        self.cache_refinement_blocks = nn.ModuleList([ResBlock(c) for c in channels])
        self.fusion_blocks = nn.ModuleList([GatedDCNFusion(c) for c in channels])
        self.mid_cache_refinement_block = ResBlock(cfg.block_out_channels[-1])
        self.mid_fusion_block = GatedDCNFusion(cfg.block_out_channels[-1])

    # diffusers reads the config arguments from the signature of __init__
    __init__.__signature__ = inspect.signature(ControlNetModel.__init__)

    def forward(self, sample, timestep, encoder_hidden_states, controlnet_cond, past_features=None, **kwargs):
        down, mid = super().forward(sample, timestep, encoder_hidden_states, controlnet_cond, return_dict=False,
                                    **kwargs)
        down, gates = list(down), []
        if past_features is not None:
            past_down, past_mid = past_features
            for i, past in enumerate(past_down):
                down[i], gate = self.fusion_blocks[i](down[i], self.cache_refinement_blocks[i](past))
                gates.append(gate)
            mid, gate = self.mid_fusion_block(mid, self.mid_cache_refinement_block(past_mid))
            gates.append(gate)
        return (down, mid), gates
