# ## sft_longform_v2
# bash /path/to/BridgeAlign/scripts/evaluation/lm_eval_harness/lm_eval_harness-0.4.8-log_samples.sh \
# xx/checkpoints/DataSyn/sft/sft_longform_v2/checkpoint-150 \
# xx/checkpoints/DataSyn/evaluation/lm-evaluation-harness-0.4.8/sft/sft_longform_v2/checkpoint-150 \
# 8 \

## sft_best_qa_v6
# bash /path/to/BridgeAlign/scripts/evaluation/lm_eval_harness/lm_eval_harness-0.4.8-log_samples.sh \
# /pcache-mnt/rw/checkpoint/54240/424407/180392838/1xx/checkpoints/DataSyn/sft/sft_best_qa_v6/checkpoint-400 \
# xx/checkpoints/DataSyn/evaluation/lm-evaluation-harness-0.4.8/sft/sft_best_qa_v6/checkpoint-400 \
# 8 \

## sft_best_qa_v6_lora
bash /path/to/BridgeAlign/scripts/evaluation/lm_eval_harness/lm_eval_harness-0.4.8-log_samples-lora.sh \
"xx/checkpoints/base/Qwen2.5-7B-Instruct" \
"/pcache-mnt/rw/checkpoint/54240/424407/180392838/1xx/checkpoints/DataSyn/sft/sft_best_qa_v6_lora/checkpoint-1287" \
"xx/checkpoints/DataSyn/evaluation/lm-evaluation-harness-0.4.8/sft/sft_best_qa_v6_lora/checkpoint-1287" \
8