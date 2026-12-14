import argparse
import logging
import math
import os
import shutil
from datetime import timedelta

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import InitProcessGroupKwargs, ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from .dataset import REDSRecurrentDataset

logger = get_logger(__name__)


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--pretrained_model_name_or_path', default='ghyouk/AVSR-Diff')
    p.add_argument('--dataset_config_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train_batch_size', type=int, default=8)
    p.add_argument('--max_train_steps', type=int, required=True)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--lr_scheduler', default='constant_with_warmup')
    p.add_argument('--lr_warmup_steps', type=int, default=500)
    p.add_argument('--gradient_accumulation_steps', type=int, default=1)
    p.add_argument('--checkpointing_steps', type=int, default=1000)
    p.add_argument('--checkpoints_total_limit', type=int, default=None)
    p.add_argument('--resume_from_checkpoint', default=None, help='path to a checkpoint or "latest"')
    p.add_argument('--dataloader_num_workers', type=int, default=8)
    p.add_argument('--mixed_precision', default=None, choices=['no', 'fp16', 'bf16'])
    return p


def setup(args):
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with='tensorboard',
        project_config=ProjectConfiguration(project_dir=args.output_dir,
                                            logging_dir=os.path.join(args.output_dir, 'logs')),
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=7200))],
    )
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - %(message)s', level=logging.INFO)
    if args.seed is not None:
        set_seed(args.seed)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    return accelerator


def get_weight_dtype(accelerator):
    return {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(accelerator.mixed_precision, torch.float32)


def get_dataloader(args):
    dataset = REDSRecurrentDataset(OmegaConf.load(args.dataset_config_path)['dataset']['train'])
    return torch.utils.data.DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, drop_last=True,
                                       num_workers=args.dataloader_num_workers, pin_memory=True,
                                       persistent_workers=args.dataloader_num_workers > 0)


def get_lr_scheduler(args, optimizer, accelerator):
    return get_scheduler(args.lr_scheduler, optimizer=optimizer,
                         num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
                         num_training_steps=args.max_train_steps * accelerator.num_processes)


def resume(args, accelerator):
    path = args.resume_from_checkpoint
    if path == 'latest':
        ckpts = [d for d in os.listdir(args.output_dir) if d.startswith('checkpoint-')]
        path = os.path.join(args.output_dir, max(ckpts, key=lambda d: int(d.split('-')[1]))) if ckpts else None
    if not path:
        return 0
    logger.info(f'Resuming from {path}')
    accelerator.load_state(path)
    return int(os.path.basename(os.path.normpath(path)).split('-')[1])


def save_checkpoint(args, accelerator, global_step):
    if args.checkpoints_total_limit is not None:
        ckpts = sorted([d for d in os.listdir(args.output_dir) if d.startswith('checkpoint-')],
                       key=lambda d: int(d.split('-')[1]))
        for d in ckpts[:max(0, len(ckpts) - args.checkpoints_total_limit + 1)]:
            shutil.rmtree(os.path.join(args.output_dir, d))
    accelerator.save_state(os.path.join(args.output_dir, f'checkpoint-{global_step}'))


def train(args, accelerator, model, dataloader, train_step):
    steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    num_epochs = math.ceil(args.max_train_steps / steps_per_epoch)
    global_step = resume(args, accelerator) if args.resume_from_checkpoint else 0
    if accelerator.is_main_process:
        accelerator.init_trackers('avsrdiff', config=vars(args))

    progress_bar = tqdm(range(args.max_train_steps), initial=global_step, disable=not accelerator.is_local_main_process)
    for epoch in range(global_step // steps_per_epoch, num_epochs):
        for batch in dataloader:
            with accelerator.accumulate(model):
                logs = train_step(batch)
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                if accelerator.is_main_process and global_step % args.checkpointing_steps == 0:
                    save_checkpoint(args, accelerator, global_step)
                accelerator.wait_for_everyone()
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break
    accelerator.wait_for_everyone()
