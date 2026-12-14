accelerate launch --num_processes 2 train_stage2.py \
  --dataset_config_path configs/reds_stage2.yaml \
  --output_dir experiments/stage2 \
  --train_batch_size 8 \
  --patch_size 96 \
  --learning_rate 1e-4 \
  --lr_scheduler cosine \
  --lr_warmup_steps 1000 \
  --max_train_steps 100000 \
  --resume_from_checkpoint latest

accelerate launch --num_processes 2 train_stage2.py \
  --dataset_config_path configs/reds_stage2.yaml \
  --output_dir experiments/stage2_gan \
  --pretrained_decoder_path experiments/stage2/decoder.safetensors \
  --gan \
  --train_batch_size 8 \
  --patch_size 96 \
  --learning_rate 5e-5 \
  --lr_scheduler constant_with_warmup \
  --lr_warmup_steps 500 \
  --max_train_steps 40000 \
  --resume_from_checkpoint latest
