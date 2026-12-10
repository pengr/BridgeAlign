#!/bin/bash
. /path/to/BridgeAlign/scripts/vars
source $CONDA_DIR/bin/activate
conda activate base

FILES=(
    train_chunk1_half1 
    train_chunk1_half2 
    train_chunk1_half3 
    train_chunk1_half4 
    train_chunk1_half5 
    train_chunk1_half6 
    train_chunk1_half7 
    train_chunk1_half8 
    train_chunk1_half9 
    train_chunk1_half10 
    train_chunk1_half11 
    train_chunk1_half12

    train_chunk2_half1
    train_chunk2_half2
    train_chunk2_half3
    train_chunk2_half4
    train_chunk2_half5
    train_chunk2_half6
    train_chunk2_half7
    train_chunk2_half8
    train_chunk2_half9
    train_chunk2_half10
    train_chunk2_half11
    train_chunk2_half12

    train_chunk3_half1
    train_chunk3_half2
    train_chunk3_half3
    train_chunk3_half4
    train_chunk3_half5
    train_chunk3_half6
    train_chunk3_half7
    train_chunk3_half8
    train_chunk3_half9
    train_chunk3_half10
    train_chunk3_half11
    train_chunk3_half12

    train_chunk4_half1
    train_chunk4_half2
    train_chunk4_half3
    train_chunk4_half4
    train_chunk4_half5
    train_chunk4_half6
    train_chunk4_half7
    train_chunk4_half8
    train_chunk4_half9
    train_chunk4_half10
    train_chunk4_half11
    train_chunk4_half12

    train_chunk5_half1
    train_chunk5_half2
    train_chunk5_half3
    train_chunk5_half4
    train_chunk5_half5
    train_chunk5_half6
    train_chunk5_half7
    train_chunk5_half8
    train_chunk5_half9
    train_chunk5_half10
    train_chunk5_half11
    train_chunk5_half12

    train_chunk6_half1
    train_chunk6_half2
    train_chunk6_half3
    train_chunk6_half4
    train_chunk6_half5
    train_chunk6_half6
    train_chunk6_half7
    train_chunk6_half8
    train_chunk6_half9
    train_chunk6_half10
    train_chunk6_half11
    train_chunk6_half12

    train_chunk7_half1
    train_chunk7_half2
    train_chunk7_half3
    train_chunk7_half4
    train_chunk7_half5
    train_chunk7_half6
    train_chunk7_half7
    train_chunk7_half8
    train_chunk7_half9
    train_chunk7_half10
    train_chunk7_half11
    train_chunk7_half12

    train_chunk8_half1
    train_chunk8_half2
    train_chunk8_half3
    train_chunk8_half4
    train_chunk8_half5
    train_chunk8_half6
    train_chunk8_half7
    train_chunk8_half8
    train_chunk8_half9
    train_chunk8_half10
    train_chunk8_half11
    train_chunk8_half12

    train_chunk9_half1
    train_chunk9_half2
    train_chunk9_half3
    train_chunk9_half4
    train_chunk9_half5
    train_chunk9_half6
    train_chunk9_half7
    train_chunk9_half8
    train_chunk9_half9
    train_chunk9_half10
    train_chunk9_half11
    train_chunk9_half12

    train_chunk10_half1
    train_chunk10_half2
    train_chunk10_half3
    train_chunk10_half4
    train_chunk10_half5
    train_chunk10_half6
    train_chunk10_half7
    train_chunk10_half8
    train_chunk10_half9
    train_chunk10_half10
    train_chunk10_half11
    train_chunk10_half12
    # validation
    # test
    )

# --model_name_or_path可更换为: /path/to/checkpoints/base/Llama-3_3-Nemotron-Super-49B-v1
## max_token要改!!!!!!!!!!!!
/path/to/data/BridgeAlign/Slimpajama-627B-v3/reverse_text/quality_annotate/train_chunk1_half1_reverse_text_quality_annotated
for FILE in "${FILES[@]}"; do
    python $CODE_DIR/code/simplify_round/simplify_round1_qwen3_4align.py \
        --model_name_or_path xx/checkpoints/base/Qwen3-30B-A3B \
        --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/judge_filter/${FILE}_reverse_text_quality_annotated \
        --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/round1/simplify_round1/${FILE}_simplify_round1 \
        --prompt_path $CODE_DIR/prompts/en_simplify_round1_v13.txt \
        --system_prompt_path $CODE_DIR/prompts/en_simplify_round_sys_v3.txt \
        --input_field "refined_text" \
        --output_field "round1_text" \
        --score_field "refined_text_quality_annotate" \
        --length_field "refined_text_length" \
        --weighted_score "refined_text_weighted_score" \
        --input_field_v2 "reverse_text_best" \
        --score_field_v2 "reverse_text_best_quality_annotate" \
        --length_field_v2 "reverse_text_best_length" \
        --weighted_score_v2 "reverse_text_best_weighted_score" \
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
        --batch_size 1000 \
        --save_workers 8 \
        --use_fast \
        --shard 10 0 \
        --ignore_columns "prompt";

    # python $CODE_DIR/code/postprocess_data/extract_text.py \
    #     --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/simplify_round1/${FILE}_simplify_round1 \
    #     --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/simplify_round1/${FILE}_simplify_round1_ext \
    #     --target_field "round1_text" \
    #     --batch_size 10000 \
    #     --save_workers 8 \
    #     --shard 1 0 \
    #     --save_format "arrow";

    # python $CODE_DIR/code/quality_filtering/quality_annotate_v2.py \
    #     --model_name_or_path $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct \
    #     --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/simplify_round1/${FILE}_simplify_round1_ext \
    #     --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/simplify_round1/${FILE}_simplify_round1_quality_annotated \
    #     --prompt_path $CODE_DIR/prompts/en_hss_quality_rating_v3.txt \
    #     --system_prompt_path $CODE_DIR/prompts/en_hss_quality_rating_sys.txt \
    #     --input_field "round1_text" \
    #     --output_field "round1_text_quality_annotate" \
    #     --field_score "round1_text_weighted_score" \
    #     --n 1 \
    #     --best_of 1 \
    #     --presence_penalty 0.0 \
    #     --frequency_penalty 0.0 \
    #     --repetition_penalty 1.0 \
    #     --temperature 0.0 \
    #     --top_p 1.0 \
    #     --top_k -1 \
    #     --seed 42 \
    #     --max_tokens 1024 \
    #     --batch_size 10000 \
    #     --save_workers 16 \
    #     --use_fast \
    #     --shard 1 0;

    # python $CODE_DIR/code/reverse_instruct/reverse_instruction.py \
    #   --model_name_or_path xx/checkpoints/base/Llama-3.3-70B-Instruct \
    #   --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/simplify_round1/${FILE}_simplify_round1_quality_annotated \
    #   --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_instruct/v1/${FILE}_reverse_instruct_round1 \
    #   --prompt_path $CODE_DIR/prompts/en_reverse_best_gen_v14.txt \
    #   --system_prompt_path $CODE_DIR/prompts/en_reverse_sys_v1.txt \
    #   --seed 42 \
    #   --temperature 0.6 \
    #   --top_p 0.9 \
    #   --max_tokens 4096 \
    #   --batch_size 1000 \
    #   --use_fast \
    #   --input_field "round1_text" \
    #   --quality_field "round1_text_quality_annotate" \
    #   --input_text_len_field "round1_text_length" \
    #   --output_field "round1_reverse_instruct" \
    #   --save_workers 16 \
    #   --shard 1 0;

    # python $CODE_DIR/code/reverse_text/reverse_text_v2.py \
    # --model_name_or_path $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct \
    # --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_instruct/v1/${FILE}_reverse_instruct_round1 \
    # --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_text/v1/${FILE}_reverse_text_round1 \
    # --system_prompt_path $CODE_DIR/prompts/en_simplify_round_sys_v3.txt \
    # --input_field "round1_reverse_instruct" \
    # --output_field "round1_reverse_text" \
    # --n 1 \
    # --best_of 1 \
    # --presence_penalty 0.0 \
    # --frequency_penalty 0.0 \
    # --repetition_penalty 1.0 \
    # --temperature 0.6 \
    # --top_p 0.9 \
    # --top_k -1 \
    # --seed 42 \
    # --max_tokens 4096 \
    # --batch_size 10000 \
    # --save_workers 8 \
    # --use_fast \
    # --shard 1 0 \
    # --save_format "arrow";

    # python $CODE_DIR/code/reverse_instruct/QA_consistency_judge.py \
    #     --model_name_or_path $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct \
    #     --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_text/v1/${FILE}_reverse_text_round1 \
    #     --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_instruct_score/v1/${FILE}_reverse_instruct_score_round1 \
    #     --prompt_path $CODE_DIR/prompts/en_QA_consistency_v4.txt \
    #     --system_prompt_path $CODE_DIR/prompts/en_QA_consistency_sys.txt \
    #     --text_field "round1_text" \
    #     --instrcution_field "round1_reverse_instruct" \
    #     --reverse_text_field "round1_reverse_text" \
    #     --output_field "round1_score_result_llama_judge" \
    #     --n 1 \
    #     --best_of 1 \
    #     --presence_penalty 0.0 \
    #     --frequency_penalty 0.0 \
    #     --repetition_penalty 1.0 \
    #     --temperature 0.0 \
    #     --top_p 1.0 \
    #     --top_k -1 \
    #     --seed 42 \
    #     --max_tokens 4096 \
    #     --batch_size 1000 \
    #     --save_workers 16 \
    #     --use_fast \
    #     --shard 1 0 \
    #     --save_format "arrow";

    # python $CODE_DIR/code/reverse_instruct/QA_consistency_filter.py \
    #     --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_instruct_score/v1/${FILE}_reverse_instruct_score_round1 \
    #     --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_instruct_score/v1/${FILE}_reverse_instruct_score_round1_filtered \
    #     --score_key "round1_score_result_llama_judge" \
    #     --save_workers 4 \
    #     --num_workers 4 \
    #     --shard 1 0 \
    #     --seed 42

    # python $CODE_DIR/code/quality_filtering/quality_annotate_v2.py \
    #     --model_name_or_path $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct \
    #     --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/reverse_instruct_score/v1/${FILE}_reverse_instruct_score_round1_filtered \
    #     --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v2/round1/quality_annotate/reverse_round1/v1/${FILE}_reverse_round1_quality_annotated \
    #     --prompt_path $CODE_DIR/prompts/en_hss_quality_rating_v3.txt \
    #     --system_prompt_path $CODE_DIR/prompts/en_hss_quality_rating_sys.txt \
    #     --input_field "round1_reverse_text" \
    #     --output_field "round1_reverse_text_quality_annotate" \
    #     --field_score "round1_reverse_text_weighted_score" \
    #     --n 1 \
    #     --best_of 1 \
    #     --presence_penalty 0.0 \
    #     --frequency_penalty 0.0 \
    #     --repetition_penalty 1.0 \
    #     --temperature 0.0 \
    #     --top_p 1.0 \
    #     --top_k -1 \
    #     --seed 42 \
    #     --max_tokens 1024 \
    #     --batch_size 10000 \
    #     --save_workers 16 \
    #     --use_fast \
    #     --shard 1 0;
done