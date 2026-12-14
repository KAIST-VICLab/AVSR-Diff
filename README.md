<div align="center">
<h2>AVSR-Diff (ECCV 2026)</h2>

<div>&nbsp;&nbsp;
    <a href='https://geunhyukyouk.github.io/' target='_blank'>Geunhyuk Youk</a><sup>1</sup>&nbsp;
    <a href='https://jeonghyeokdo.github.io/' target='_blank'>Jeonghyeok Do</a><sup>1</sup>&nbsp;
    <a href='https://dayna-k.github.io/' target='_blank'>Dayeon Kim</a><sup>1</sup>&nbsp;
    <a href='https://sites.google.com/view/ozbro/' target='_blank'>Jihyong Oh</a><sup>† 2</sup>&nbsp;
    <a href='https://www.viclab.kaist.ac.kr/' target='_blank'>Munchurl Kim</a><sup>† 1</sup>
</div>
<div>
    <sup>1</sup>Korea Advanced Institute of Science and Technology (KAIST), South Korea
</div>
<div>
    <sup>2</sup>Chung-Ang University, South Korea
</div>
<div>
    <sup>†</sup>Co-corresponding authors
</div>
</div>

<div>
    <h4 align="center">
        <a href="https://kaist-viclab.github.io/AVSR-Diff/" target='_blank'>
        <img src="https://img.shields.io/badge/🐳-Project%20Page-blue">
        </a>
        <a href="https://arxiv.org/abs/2607.00987" target='_blank'>
        <img src="https://img.shields.io/badge/arXiv-2607.00987-b31b1b.svg">
        </a>
        <a href="https://huggingface.co/ghyouk/AVSR-Diff" target='_blank'>
        <img src="https://img.shields.io/badge/🤗-Model-yellow">
        </a>
        <img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/KAIST-VICLab/AVSR-Diff">
    </h4>
</div>

---

<div align="center">
    <h4>
        This repository is the official implementation of "AVSR-Diff: Scale-Agnostic Diffusion Priors for Temporally Consistent Arbitrary-Scale Video Super-Resolution".
    </h4>
</div>

## 📧 News
- **December 14, 2026:** Code and pretrained models are released.
- **July 1, 2026:** This repository is created.
- **June 18, 2026:** AVSR-Diff is accepted to **ECCV 2026** 🎉

## 📖 Abstract
Diffusion models have significantly advanced video super-resolution (VSR) but remain largely constrained to fixed upsampling scales. Conversely, while coordinate-based arbitrary-scale VSR methods offer scale flexibility, they inherently suffer from severe over-smoothing at large scaling factors. Integrating generative priors with continuous decoding is promising but currently hindered by severe temporal flickering caused by the stochasticity of diffusion sampling. To address this, we propose **AVSR-Diff** (Arbitrary-scale Video Super-Resolution with Diffusion), a novel decoupled framework that separates scale-agnostic latent denoising from continuous coordinate rendering, effectively avoiding computationally heavy resolution-specific sampling. Our approach introduces a **Temporally-Gated Feature Recurrence (TGFR)** module to extract strictly aligned, temporally consistent latent priors. Furthermore, we design a continuous video VAE decoder incorporating a **Scale-Aware Fourier Refinement (SAFR)** module to dynamically adapt frequency components to any target scale. Extensive experiments demonstrate that AVSR-Diff consistently preserves high-frequency details and strong temporal stability across various scales, surpassing state-of-the-art arbitrary-scale baselines. Remarkably, our framework outperforms recent fixed-scale generative models even on their native resolution.

## 🖼️ Method Overview

**AVSR-Diff** is a decoupled framework built upon a pre-trained single-image super-resolution LDM (**SD×4 Upscaler**), decomposed into two stages: **scale-agnostic latent denoising** and **arbitrary-scale continuous decoding**.

- A trainable **ControlNet** guides the frozen denoising U-Net for scale-agnostic latent denoising. The **Temporally-Gated Feature Recurrence (TGFR)** module aligns and dynamically gates recurrent features across adjacent frames, suppressing the diffusion-inherent temporal flickering.
- The denoised latent sequence is decoded by the **Continuous Video Decoder**, which employs the **Scale-Aware Fourier Refinement (SAFR)** module to conditionally modulate high-frequency details based on the target scale, enabling high-fidelity, temporally consistent rendering at any continuous resolution.

<div align="center">
    <img src="assets/network.png" alt="Overview of AVSR-Diff" width="100%">
</div>

## 📊 Results

### Memory Efficiency
AVSR-Diff performs diffusion sampling entirely within a fixed LR latent space, so its peak GPU memory stays nearly **constant** regardless of the target scale, while resolution-specific baselines (e.g., VEnhancer) grow rapidly.

<div align="center">
    <img src="assets/memory.png" alt="Peak GPU Memory vs. Target Scale" width="50%">
</div>

### Qualitative Comparison
Across arbitrary and large scaling factors, AVSR-Diff synthesizes sharp, faithful textures while preserving structural fidelity, without the over-smoothing of regression-based methods or the structural distortions of prior generative baselines.

<div align="center">
    <img src="assets/qualitative.png" alt="Qualitative Comparison across scales" width="100%">
</div>

## ⚙️ Installation

```bash
git clone https://github.com/KAIST-VICLab/AVSR-Diff.git
cd AVSR-Diff
conda create -n avsrdiff python=3.10 -y
conda activate avsrdiff
pip install -r requirements.txt
```

## 📦 Pretrained Models

All weights, including the SD×4 Upscaler components from [StableVSR](https://huggingface.co/claudiom4sir/StableVSR), are in our Hugging Face repository: [https://huggingface.co/ghyouk/AVSR-Diff](https://huggingface.co/ghyouk/AVSR-Diff)

They are downloaded automatically on the first run. To keep a local copy instead, download them and pass `--model_path checkpoints`:

```bash
hf download ghyouk/AVSR-Diff --local-dir checkpoints
```

```
checkpoints/
├── controlnet/                                      # Stage 1: TGFR ControlNet
├── decoder.safetensors                              # Stage 2: Continuous Video Decoder
└── unet/ vae/ text_encoder/ tokenizer/ scheduler/   # SD×4 Upscaler (StableVSR)
```

## 📁 Datasets

```
datasets/
├── REDS/
│   ├── train_sharp/                  # training GT (000 ... 269)
│   └── train_sharp_bicubic/X4/       # training LR
└── REDS4/
    ├── GT/                           # 000, 011, 015, 020
    └── LR/X2, X2.5, X3.25, X3.5, X4, X6, X8/
```

Training uses the REDS training clips without the REDS4 clips (`configs/meta_info_REDS_train.txt`). The arbitrary-scale LR frames are generated from the GT with MATLAB bicubic `imresize` (`tools/generate_lr.m`); `X4` is identical to the official REDS bicubic ×4 set.

## 🚀 Inference

```bash
python inference.py --input_dir datasets/REDS4/LR/X4 --output_dir results/REDS4_x4 --scale 4
```

- `--scale` can be any value (e.g., `2.5`, `6`). `--out_size H W` sets the output size directly.
- `--latent_dir` saves the Stage-1 latents and reuses them when they exist. Stage 1 does not depend on the scale, so the same latents can be decoded at several scales.
- `--tile_size 256` runs Stage 1 on overlapping tiles for large inputs (used for ×2 on REDS4).
- `--input_dir` is either a folder of frames or a folder of sequences.
- `--model_path` is the Hugging Face repo id `ghyouk/AVSR-Diff` by default; a local folder (e.g., `checkpoints`) also works.

## 📏 Evaluation

```bash
python evaluate.py --output_dir results/REDS4_x4 --gt_dir datasets/REDS4/GT
```

Results of the released models on REDS4 ×4:

| PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | tLPIPS ↓ | tOF ↓ |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 28.75 | 0.8204 | 0.0954 | 0.0442 | 0.0042 | 0.1679 |

Stage 1 is a stochastic sampler, so the numbers vary slightly with the seed.

## 🔥 Training

```bash
bash scripts/train_stage1.sh   # Stage 1: TGFR ControlNet (4 GPUs × batch 8, 30K iterations)
bash scripts/train_stage2.sh   # Stage 2: decoder, phase 1 (L1 + LPIPS, 100K) and phase 2 (+ GAN, 40K), 2 GPUs × batch 8
```

## 📑 Citation
If you find AVSR-Diff useful, please consider citing:
```BibTeX
@inproceedings{youk2026avsr,
  author    = {Youk, Geunhyuk and Do, Jeonghyeok and Kim, Dayeon and Oh, Jihyong and Kim, Munchurl},
  title     = {AVSR-Diff: Scale-Agnostic Diffusion Priors for Temporally Consistent Arbitrary-Scale Video Super-Resolution},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```

## 🙏 Acknowledgements
This code is built on [StableVSR](https://github.com/claudiom4sir/StableVSR), [diffusers](https://github.com/huggingface/diffusers), [BasicSR](https://github.com/XPixelGroup/BasicSR), and [LIIF](https://github.com/yinboc/liif).

## 📜 License
The code is released under the [MIT License](LICENSE). The pretrained weights are derived from the SD×4 Upscaler and are released under the CreativeML Open RAIL++-M License (see the [Hugging Face repository](https://huggingface.co/ghyouk/AVSR-Diff)).

## 📬 Contact
**For any questions, please contact rmsgurkjg@kaist.ac.kr via email.**
