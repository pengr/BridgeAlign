# 外部传入参数
CKPT=$1
OUT=$2
BSZ=$3

#!/bin/bash
. /path/to/BridgeAlign/scripts/vars
source /opt/conda/bin/activate
conda activate base

## 用不上
# export HF_ENDPOINT=https://hf-mirror.com
# export MKL_THREADING_LAYER=GNU
export NLTK_DATA="xx/data/base/nltk_data"

# 执行当前checkpoint的lm-evaluation-harness
cd /path/to/benchmark/lm-evaluation-harness-0.4.8
if [ ! -n "$BSZ" ] ; then BSZ="auto:4" ; fi
echo Eval Model: $CKPT
echo "Running checkpoint $CKPT with batch size $BSZ to output_path $OUT"

echo Task: hellaswag
OUTFILES=${OUT}/hellaswag
lm_eval --model hf \
    --model_args pretrained=$CKPT,parallelize=True \
    --tasks "hellaswag" \
    --num_fewshot 6 \
    --system_instruction "You are a helpful assistant. /no_think" \
    --output_path "$OUTFILES" \
    --batch_size $BSZ \
    --write_out \

# echo Task: truthfulqa_mc2
## 只有truthfulqa是鸿羽本地运行lm-eval从hf_mirror拉下来的，自动处理的缓存文件，需要设置HF_HOME
# env HF_HOME='/pcache-mnt/rw/checkpoint/54240/424407/180392838/1/path/to/benchmark/lm-evaluation-harness-0.4.8/lm_eval/datasets'
# OUTFILES=${OUT}/truthfulqa_mc2
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks "truthfulqa_mc2" \
#     --num_fewshot 0 \
#     --output_path "$OUTFILES" \
#     --system_instruction "You are a helpful assistant. /no_think" \
#     --batch_size $BSZ \
#     --write_out \
#     --trust_remote_code
    
# echo Task: ifeval
# OUTFILES=${OUT}/ifeval
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks "ifeval" \
#     --num_fewshot 8 \
#     --gen_kwargs temperature=0.6,top_p=0.95,top_k=20,do_sample=true \
#     --system_instruction "You are a helpful assistant. /no_think" \
#     --output_path "$OUTFILES" \
#     --batch_size $BSZ \
#     --write_out \

# echo "Task: storycloze_2018"
# OUTFILES=${OUT}/storycloze_2018
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks storycloze_2018 \
#     --num_fewshot 0 \
#     --system_instruction "You are a helpful assistant. /no_think" \
#     --output_path "$OUTFILES" \
#     --batch_size 1 \
#     --write_out \
#     --trust_remote_code

# echo Task: mmlu
# OUTFILES=${OUT}/mmlu
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks "mmlu" \
#     --num_fewshot 5 \
#     --system_instruction "You are a helpful assistant. /no_think" \
#     --output_path "$OUTFILES" \
#     --batch_size $BSZ \
#     --write_out

echo "Task: CoQA"
OUTFILES=${OUT}/CoQA
lm_eval --model hf \
    --model_args pretrained=$CKPT,parallelize=True \
    --tasks "coqa" \
    --num_fewshot 0 \
    --system_instruction "You are a helpful assistant. /no_think" \
    --output_path "$OUTFILES" \
    --batch_size $BSZ \
    --gen_kwargs temperature=0.6,top_p=0.95,top_k=20,do_sample=true,repetition_penalty=1.05 \
    --write_out

#######物理数据集，不用跑，跟我们任务没什么关系
# echo Task: piqa
# OUTFILES=${OUT}/piqa
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks piqa \
#     --num_fewshot 6 \
#     --output_path "$OUTFILES" \
#     --batch_size $BSZ \
#     --write_out

##########复现不出来，它自己在yaml目录下重写了一个task.py覆写了api/task.py
## scrolls_narrativeqa 太大了,scrolls_contractnli,scrolls_govreport,scrolls_qasper,scrolls_qmsum,scrolls_quality,scrolls_summscreenfd
# echo Task: scrolls
# OUTFILES=${OUT}/scrolls
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks "scrolls_contractnli" \
#     --num_fewshot 0 \
#     --output_path "$OUTFILES" \
#     --batch_size $BSZ \
#     --write_out \