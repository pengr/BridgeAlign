#!/bin/bash
. /path/to/BridgeAlign/scripts/vars
source $CONDA_DIR/bin/activate
conda activate base

# input_files="$DATA_DIR/DataSyn/Slimpajama-627B-v2/reverse_text/validation_reverse_text_best $DATA_DIR/DataSyn/Slimpajama-627B-v2/reverse_text/test_reverse_text_best "
# for chunk in {1..10}; do
#     for half in {1..12}; do
#         input_files+="$DATA_DIR/DataSyn/Slimpajama-627B-v3/round1/quality_annotated/train_chunk${chunk}_half${half}_quality_annotated_round1 "
#     done
# done
input_files="/path/to/data/BridgeAlign/Slimpajama-627B-v3/api_r1/quality_annotated"
## 'alignment_best_qa'，这里不需要跑，靠'alignment_multi_turn'去抽，没有--balance_domains,
python /path/to/BridgeAlign/code/postprocess_data/prepare_training_data_v2.py \
--input ${input_files} \
--output /path/to/data/BridgeAlign/Slimpajama-627B-v3/alignment/alignment_simplified_r1_all \
--val_ratio 0.02 \
--data_type 'alignment_all' \
--shard 1 0 \
--seed 42 \
--num_workers 16 \
--keep_columns 'refined_text' \
'reverse_instruct_best' \
'reverse_text_best' \
'round1_text' \
'refined_text_weighted_score' \
'reverse_text_best_weighted_score' \
'round1_text_weighted_score' \
'content' \
'r1_weighted_score' \
'domain' \
--system_prompt "You are a helpful assistant." \
