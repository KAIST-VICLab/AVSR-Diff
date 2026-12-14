python inference.py \
  --input_dir datasets/REDS4/LR/X4 \
  --output_dir results/REDS4_x4 \
  --scale 4 \
  --latent_dir results/REDS4_latents

python evaluate.py --output_dir results/REDS4_x4 --gt_dir datasets/REDS4/GT
