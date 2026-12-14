# AVSR-Diff

Official PyTorch implementation of **AVSR-Diff** (ECCV 2026) · [arXiv](https://arxiv.org/abs/2607.00987)

AVSR-Diff performs arbitrary-scale video super-resolution in two decoupled stages:

1. **Scale-agnostic latent denoising.** The SD ×4 upscaler (StableVSR weights) is guided by a ControlNet with Temporally-Gated Feature Recurrence (TGFR) and produces temporally consistent latents.
2. **Continuous video decoding.** A continuous video decoder decodes these latents at any scale. It combines scale-aware modulation, bidirectional TGFR, Scale-Aware Fourier Refinement (SAFR) and a LIIF head.

## Installation

```bash
conda create -n avsrdiff python=3.10 -y
conda activate avsrdiff
pip install -r requirements.txt
```

## Checkpoints

All weights, including the SD ×4 upscaler components from [StableVSR](https://huggingface.co/claudiom4sir/StableVSR), are in our Hugging Face repository (TODO: link):

```bash
huggingface-cli download <hf-repo> --local-dir checkpoints
```

```
checkpoints/
├── controlnet/                       # Stage 1: TGFR ControlNet
├── decoder.safetensors               # Stage 2: continuous video decoder
├── decoder_phase1.safetensors        # Stage 2 after phase 1 (only needed to train phase 2)
└── unet/ vae/ text_encoder/ tokenizer/ scheduler/   # SD x4 upscaler (StableVSR)
```

The weights are released under the CreativeML Open RAIL++-M License (see the Hugging Face repository).

## Datasets

```
datasets/
├── REDS/
│   ├── train_sharp/                  # training GT  (000 ... 269)
│   └── train_sharp_bicubic/X4/       # training LR
└── REDS4/
    ├── GT/                           # 000, 011, 015, 020
    └── LR/X2, X2.5, X3.25, X3.5, X4, X6, X8/
```

Training uses the REDS training clips without the REDS4 clips (`configs/meta_info_REDS_train.txt`). The arbitrary-scale LR frames are generated from the GT with MATLAB bicubic `imresize` (`tools/generate_lr.m`). `X4` is identical to the official REDS bicubic ×4 set.

## Inference

```bash
python inference.py --input_dir datasets/REDS4/LR/X4 --output_dir results/REDS4_x4 --scale 4
```

- `--scale` can be any value (e.g. `2.5`, `6`). Alternatively, `--out_size H W` sets the output size directly.
- `--latent_dir` saves the Stage-1 latents and reuses them when they exist. Stage 1 does not depend on the scale, so the same latents can be decoded at several scales.
- `--tile_size 256` runs Stage 1 on overlapping tiles for large inputs. We used it for ×2 on REDS4.
- `--input_dir` is either a folder of frames or a folder of sequences.
- `--model_path` is `checkpoints` by default; a Hugging Face repo id also works.

## Evaluation

```bash
python evaluate.py --output_dir results/REDS4_x4 --gt_dir datasets/REDS4/GT
```

Results of the released checkpoints on REDS4 ×4:

| PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLPIPS ↓ | tOF ↓ |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 28.75 | 0.8204 | 0.0954 | 0.0442 | 0.0042 | 0.1679 |

Stage 1 is a stochastic sampler, so the numbers vary slightly with the seed.

## Training

```bash
bash scripts/train_stage1.sh   # Stage 1: TGFR ControlNet (4 GPUs x batch 8, 30K iterations)
bash scripts/train_stage2.sh   # Stage 2: decoder, phase 1 (L1 + LPIPS, 100K) and phase 2 (+ GAN, 40K), 2 GPUs x batch 8
```

## Citation

```bibtex
@inproceedings{avsrdiff2026,
  title     = {TODO},
  author    = {TODO},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## Acknowledgements

This code is built on [StableVSR](https://github.com/claudiom4sir/StableVSR), [diffusers](https://github.com/huggingface/diffusers), [BasicSR](https://github.com/XPixelGroup/BasicSR) and [LIIF](https://github.com/yinboc/liif).
