export NCCL_IB_TC=16
export NCCL_IB_SL=5
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=bond1
export NCCL_DEBUG=WARN
export NCCL_IB_HCA=mlx5_bond
export NCCL_IB_TIMEOUT=22
export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_MIN_NCHANNELS=4
export NCCL_NET_PLUGIN=none
export ACCL_C4_STATS_MODE=CONN
export ACCL_IB_SPLIT_DATA_NUM=4
export ACCL_IB_QPS_LOAD_BALANCE=1
export ACCL_IB_GID_INDEX_FIX=1
export ACCL_LOG_TIME=1
export WANDB_MODE=offline
export WANDB_DIR=${INPUT_PATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

accelerate launch ./code/alignment/DPO/Trainer.py \
    --dpo1_train_dataset_path /path/to/data/alignment_multi_turn/train_demo.jsonl \
    --dpo2_train_dataset_path /path/to/data/alignment_multi_turn/train_demo.jsonl \
    --dpo1_eval_dataset_path /path/to/data/alignment_multi_turn/val_demo.jsonl \
    --dpo2_eval_dataset_path /path/to/data/alignment_multi_turn/val_demo.jsonl \
    --output_sft_model_path /path/to/checkpoints/base/Qwen2.5-7B-Instruct \
    --output_dpo1_model_path /path/to/checkpoints/base/Qwen2.5-7B-Instruct \
    --output_dpo2_model_path /path/to/checkpoints/DataSyn/alignment/DPO/dpo2_model \
    --num_train_epochs_dpo 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate_dpo 7e-7 \
    --max_seq_length 5120 \
    --max_prompt_length 1024 \
    --max_target_length 4096 \
    --logging_steps 1 \
    --save_strategy "steps" \
    --save_steps 100 \
    --eval_strategy "steps" \
    --eval_steps 100 \
    --load_best_model_at_end False \
    --save_total_limit 15 \
    --bf16 \
    --gradient_checkpointing \
    --report_to "none" \
    --stages_to_run dpo1 \
    --deepspeed ./code/alignment/DPO/ds_config_zero3_llama.json \