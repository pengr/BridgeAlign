#!/bin/bash
. /path/to/BridgeAlign/scripts/vars
source $CONDA_DIR/bin/activate
conda activate base

FILES=(
    # train_chunk1_half1 
    # train_chunk1_half2 
    # train_chunk1_half3 
    # train_chunk1_half4 
    # train_chunk1_half5 
    # train_chunk1_half6 
    # train_chunk1_half7 
    # train_chunk1_half8 
    # train_chunk1_half9 
    # train_chunk1_half10 
    # train_chunk1_half11 
    train_chunk1_half12

    # train_chunk2_half1
    # train_chunk2_half2
    # train_chunk2_half3
    # train_chunk2_half4
    # train_chunk2_half5
    # train_chunk2_half6
    # train_chunk2_half7
    # train_chunk2_half8
    # train_chunk2_half9
    # train_chunk2_half10
    # train_chunk2_half11
    # train_chunk2_half12

    # train_chunk3_half1
    # train_chunk3_half2
    # train_chunk3_half3
    # train_chunk3_half4
    # train_chunk3_half5
    # train_chunk3_half6
    # train_chunk3_half7
    # train_chunk3_half8
    # train_chunk3_half9
    # train_chunk3_half10
    # train_chunk3_half11
    # train_chunk3_half12

    # train_chunk4_half1
    # train_chunk4_half2
    # train_chunk4_half3
    # train_chunk4_half4
    # train_chunk4_half5
    # train_chunk4_half6
    # train_chunk4_half7
    # train_chunk4_half8
    # train_chunk4_half9
    # train_chunk4_half10
    # train_chunk4_half11
    # train_chunk4_half12

    # train_chunk5_half1
    # train_chunk5_half2
    # train_chunk5_half3
    # train_chunk5_half4
    # train_chunk5_half5
    # train_chunk5_half6
    # train_chunk5_half7
    # train_chunk5_half8
    # train_chunk5_half9
    # train_chunk5_half10
    # train_chunk5_half11
    # train_chunk5_half12

    # train_chunk6_half1
    # train_chunk6_half2
    # train_chunk6_half3
    # train_chunk6_half4
    # train_chunk6_half5
    # train_chunk6_half6
    # train_chunk6_half7
    # train_chunk6_half8
    # train_chunk6_half9
    # train_chunk6_half10
    # train_chunk6_half11
    # train_chunk6_half12

    # train_chunk7_half1
    # train_chunk7_half2
    # train_chunk7_half3
    # train_chunk7_half4
    # train_chunk7_half5
    # train_chunk7_half6
    # train_chunk7_half7
    # train_chunk7_half8
    # train_chunk7_half9
    # train_chunk7_half10
    # train_chunk7_half11
    # train_chunk7_half12

    # train_chunk8_half1
    # train_chunk8_half2
    # train_chunk8_half3
    # train_chunk8_half4
    # train_chunk8_half5
    # train_chunk8_half6
    # train_chunk8_half7
    # train_chunk8_half8
    # train_chunk8_half9
    # train_chunk8_half10
    # train_chunk8_half11
    # train_chunk8_half12

    # train_chunk9_half1
    # train_chunk9_half2
    # train_chunk9_half3
    # train_chunk9_half4
    # train_chunk9_half5
    # train_chunk9_half6
    # train_chunk9_half7
    # train_chunk9_half8
    # train_chunk9_half9
    # train_chunk9_half10
    # train_chunk9_half11
    # train_chunk9_half12

    # train_chunk10_half1
    # train_chunk10_half2
    # train_chunk10_half3
    # train_chunk10_half4
    # train_chunk10_half5
    # train_chunk10_half6
    # train_chunk10_half7
    # train_chunk10_half8
    # train_chunk10_half9
    # train_chunk10_half10
    # train_chunk10_half11
    # train_chunk10_half12
    # validation
    # test
    )
    
for FILE in "${FILES[@]}"; do
  python $CODE_DIR/code/reverse_instruct/QA_consistency_judge.py \
    --model_name_or_path $HUANAN_NAS_CKPT_DIR/base/Qwen3-30B-A3B \
    --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/judge_filter/${FILE}_judge_text_refinement \
    --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/judge_filter/${FILE}_reverse_instruct_score \
    --prompt_path $CODE_DIR/prompts/en_QA_consistency_v3.txt \
    --system_prompt_path $CODE_DIR/prompts/en_QA_consistency_sys.txt \
    --text_field "text" \
    --instrcution_field "reverse_text_best" \
    --reverse_text_field "refined_text" \
    --output_field "score_result_judge" \
    --n 1 \
    --best_of 1 \
    --presence_penalty 0.0 \
    --frequency_penalty 0.0 \
    --repetition_penalty 1.0 \
    --temperature 0.6 \
    --top_p 0.95 \
    --top_k 20 \
    --seed 42 \
    --max_tokens 4096 \
    --batch_size 1000 \
    --save_workers 16 \
    --use_fast \
    --shard 1 0 \
    --save_format "arrow";
  python $CODE_DIR/code/reverse_instruct/QA_consistency_filter.py \
  --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/judge_filter/${FILE}_reverse_instruct_score \
  --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/judge_filter/${FILE}_reverse_instruct_score_filtered \
  --score_key "score_result_judge" \
  --save_workers 4 \
  --num_workers 4 \
  --shard 1 0 \
  --seed 42
done

# python ./code/reverse_instruct/QA_consistency_judge.py \
# --model_name_or_path xx/checkpoints/base/Llama-3.3-70B-Instruct \
# --input_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct/prompt_validation/reverse_instruct_best_ext_text_v2  \
# --output_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct_score/reverse_instruct_best_ext_text_text \
# --prompt_path ./prompts/en_QA_consistency_v2.txt \
# --system_prompt_path ./prompts/en_QA_consistency_sys.txt \
# --input_field "refined_text" \
# --output_field "score_result_llama_generate_llama_judge" \
# --n 1 \
# --best_of 1 \
# --presence_penalty 0.0 \
# --frequency_penalty 0.0 \
# --repetition_penalty 1.0 \
# --temperature 0.0 \
# --top_p 1.0 \
# --top_k -1 \
# --seed 42 \
# --max_tokens 4096 \
# --batch_size 1000 \
# --save_workers 4 \
# --use_fast \
# --shard 1 0 \
# --save_format "arrow"

# python /path/to/BridgeAlign/code/reverse_instruct/QA_consistency_filter.py \
#   --input_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct_score/reverse_instruct_best_ext_text_text \
#   --output_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct_score/reverse_instruct_best_ext_text_text_output \
#   --score_key "score_result_llama_generate_llama_judge" \
#   --save_workers 4 \
#   --num_workers 4 \
#   --shard 1 0 \
#   --seed 42

# python ./code/reverse_instruct/QA_consistency_judge.py \
# --model_name_or_path xx/checkpoints/base/Llama-3.3-70B-Instruct \
# --input_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct/prompt_validation/reverse_instruct_best_ext_text_v2  \
# --output_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct_score/reverse_instruct_best_ext_text_text_v3 \
# --prompt_path ./prompts/en_QA_consistency_v3.txt \
# --system_prompt_path ./prompts/en_QA_consistency_sys.txt \
# --input_field "refined_text" \
# --output_field "score_result_llama_generate_llama_judge" \
# --n 1 \
# --best_of 1 \
# --presence_penalty 0.0 \
# --frequency_penalty 0.0 \
# --repetition_penalty 1.0 \
# --temperature 0.0 \
# --top_p 1.0 \
# --top_k -1 \
# --seed 42 \
# --max_tokens 4096 \
# --batch_size 1000 \
# --save_workers 4 \
# --use_fast \
# --shard 1 0 \
# --save_format "arrow"

# python /path/to/BridgeAlign/code/reverse_instruct/QA_consistency_filter.py \
#   --input_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct_score/reverse_instruct_best_ext_text_text_v3 \
#   --output_path /path/to/data/BridgeAlign/Slimpajama-627B-v2/reverse_instruct_score/reverse_instruct_best_ext_text_text_output_v3 \
#   --score_key "score_result_llama_generate_llama_judge" \
#   --save_workers 4 \
#   --num_workers 4 \
#   --shard 1 0 \
#   --seed 42