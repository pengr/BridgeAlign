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
    # train_chunk1_half12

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
    validation
    test
    )
    
for FILE in "${FILES[@]}"; do
  python $CODE_DIR/code/reverse_instruct/reverse_instruction_qwen3.py \
  --model_name_or_path $HUANAN_NAS_CKPT_DIR/base/Qwen3-30B-A3B \
  --input_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/refine_text/${FILE}_refined_text_quality_filtered \
  --output_path $DATA_DIR/DataSyn/Slimpajama-627B-v3/reverse_instruct/v1/${FILE}_reverse_instruct_best \
  --prompt_path $CODE_DIR/prompts/en_reverse_best_gen_v14.txt \
  --system_prompt_path $CODE_DIR/prompts/en_reverse_sys_v1.txt \
  --seed 42 \
  --max_tokens 4096 \
  --batch_size 1000 \
  --use_fast \
  --input_field "refined_text" \
  --quality_field "refined_text_quality_annotate" \
  --input_text_len_field "refined_text_length" \
  --output_field "reverse_instruct_best" \
  --save_workers 16 \
  --shard 1 0 
done
