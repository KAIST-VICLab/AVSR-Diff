import torch
import torch.nn.functional as F


def flow_warp(x, flow, interp_mode='bilinear', padding_mode='zeros'):
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h), torch.arange(0, w), indexing='ij')
    grid = torch.stack((grid_x, grid_y), 2).float().type_as(x)
    vgrid = grid + flow
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    vgrid = torch.stack((vgrid_x, vgrid_y), dim=3)
    return F.grid_sample(x, vgrid, mode=interp_mode, padding_mode=padding_mode, align_corners=False)


def get_flow(of_model, target, source, rescale_factor=1):
    flow = of_model(target, source)[-1]
    if rescale_factor != 1:
        flow = F.interpolate(flow, scale_factor=1 / rescale_factor, mode='bilinear') / rescale_factor
    return flow.permute(0, 2, 3, 1)


def upsample_x4(x):
    return F.interpolate(x, scale_factor=4, mode='bicubic')


def compute_flows(of_model, frames, rescale_factor=1):
    forward, backward, prev = [], [], None
    for frame in frames:
        cur = upsample_x4(frame)
        if prev is not None:
            forward.append(get_flow(of_model, cur, prev, rescale_factor))
            backward.append(get_flow(of_model, prev, cur, rescale_factor))
        prev = cur
    return forward, backward


def warp_meet_in_the_middle(feature, flow):
    _, _, h, w = feature.shape
    up = F.interpolate(feature, size=(h * 4, w * 4), mode='nearest')
    if flow.shape[1:3] != up.shape[2:]:
        h_flow, w_flow = flow.shape[1:3]
        flow = F.interpolate(flow.permute(0, 3, 1, 2), size=up.shape[2:], mode='bilinear',
                             align_corners=False).permute(0, 2, 3, 1)
        flow[..., 0] *= w * 4 / w_flow
        flow[..., 1] *= h * 4 / h_flow
    warped = flow_warp(up, flow, padding_mode='border')
    return F.interpolate(warped, size=(h, w), mode='nearest')
