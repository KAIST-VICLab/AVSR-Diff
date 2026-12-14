import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils import data


def read_image(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR).astype(np.float32) / 255.


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).float()


class REDSRecurrentDataset(data.Dataset):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.gt_root, self.lq_root = Path(opt['dataroot_gt']), Path(opt['dataroot_lq'])
        self.keys = []
        with open(opt['meta_info_file']) as f:
            for line in f:
                if line.strip():
                    clip, num_frames = line.split()[:2]
                    self.keys += [f'{clip}/{i:08d}' for i in range(int(num_frames))]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        opt = self.opt
        num_frame, scale, gt_size = opt['num_frame'], opt['scale'], opt['gt_size']
        clip, frame = self.keys[index].split('/')

        interval = random.choice(opt.get('interval_list', [1]))
        start = int(frame)
        if start > 100 - num_frame * interval:
            start = random.randint(0, 100 - num_frame * interval)
        indices = list(range(start, start + num_frame * interval, interval))
        if opt.get('random_reverse', False) and random.random() < 0.5:
            indices.reverse()

        lqs = [read_image(self.lq_root / clip / f'{i:08d}.png') for i in indices]
        gts = [read_image(self.gt_root / clip / f'{i:08d}.png') for i in indices]

        lq_size = gt_size // scale
        top = random.randint(0, lqs[0].shape[0] - lq_size)
        left = random.randint(0, lqs[0].shape[1] - lq_size)
        lqs = [img[top:top + lq_size, left:left + lq_size] for img in lqs]
        gts = [img[top * scale:top * scale + gt_size, left * scale:left * scale + gt_size] for img in gts]

        hflip = opt.get('use_hflip', True) and random.random() < 0.5
        vflip = opt.get('use_rot', False) and random.random() < 0.5
        rot90 = opt.get('use_rot', False) and random.random() < 0.5

        def augment(img):
            if hflip:
                img = img[:, ::-1]
            if vflip:
                img = img[::-1]
            if rot90:
                img = img.transpose(1, 0, 2)
            return to_tensor(img)

        return {'lq': torch.stack([augment(img) for img in lqs]),
                'gt': torch.stack([augment(img) for img in gts]),
                'key': self.keys[index]}
