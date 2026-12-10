. /path/to/BridgeAlign/scripts/vars;
source $CONDA_DIR/bin/activate;
conda activate base;

python $CODE_DIR/code/reverse_text/reverse_text_teacher_qwen3.py \
    --model_name_or_path xx/checkpoints/base/Qwen3-30B-A3B \
    --input_path /path/to/data/BridgeAlign/Slimpajama-627B-v3/api_r1 \
    --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/reverse_text/teacher/v2/all_teacher_force_v5 \
    --system_prompt_path $CODE_DIR/prompts/en_simplify_round_sys_v3.txt \
    --prompt_path $CODE_DIR/prompts/en_teacher_forced_answering_v3.txt \
    --input_field "reverse_instruct_best" \
    --output_field "reverse_text_teacher" \
    --n 1 \
    --best_of 1 \
    --presence_penalty 0.0 \
    --frequency_penalty 0.0 \
    --repetition_penalty 1.0 \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --seed 42 \
    --max_tokens 8192 \
    --batch_size 10000 \
    --save_workers 8 \
    --use_fast \
    --shard 10 0 \
    --save_format "arrow";