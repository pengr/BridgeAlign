#!/bin/bash

# 外部传入参数
CKPT=$1
OUT=$2
BSZ=$3
DATASETS=$4 # 新增参数

. /path/to/BridgeAlign/scripts/vars
source /opt/conda/bin/activate
conda activate base

export NO_THINK=True
## 用不上
# export HF_ENDPOINT=https://hf-mirror.com
# export MKL_THREADING_LAYER=GNU
export NLTK_DATA="xx/data/base/nltk_data"

# 执行当前checkpoint的lm-evaluation-harness
LM_EVAL_HARNESS_DIR="/path/to/benchmark_nexus/lm-evaluation-harness-0.4.8"
cd "$LM_EVAL_HARNESS_DIR"

if [ ! -n "$BSZ" ] ; then BSZ="auto:4" ; fi
# 设置DATASETS默认值，新增 hellaswag
if [ -z "$DATASETS" ] ; then
    DATASETS_TO_EVAL="mmlu storycloze_2018 CoQA ifeval Collie hellaswag"
else
    DATASETS_TO_EVAL="$DATASETS"
fi

echo Eval Model: "$CKPT"
echo "Running checkpoint $CKPT with batch size $BSZ to output_path $OUT"
echo "Evaluating datasets: $DATASETS_TO_EVAL"

# Iterate over each dataset specified
for dataset_name in $DATASETS_TO_EVAL; do
    echo "Task: $dataset_name"
    OUTFILES="${OUT}/${dataset_name}"

    case "$dataset_name" in
        "mmlu")
            lm_eval --model hf \
                --model_args pretrained="$CKPT" \
                --tasks "mmlu" \
                --num_fewshot 5 \
                --output_path "$OUTFILES" \
                --system_instruction "/no_think" \
                --batch_size "1" \
                --write_out \
                --log_samples
            ;;
        "storycloze_2018")
                lm_eval --model hf \
                --model_args pretrained="$CKPT" \
                --tasks storycloze_2018 \
                --num_fewshot 0 \
                --output_path "$OUTFILES" \
                --system_instruction "/no_think" \
                --batch_size 1 \
                --write_out \
                --trust_remote_code \
                --log_samples

            ;;
        "CoQA")
            lm_eval --model hf \
                --model_args pretrained="$CKPT" \
                --tasks "coqa" \
                --num_fewshot 0 \
                --output_path "$OUTFILES" \
                --system_instruction "/no_think" \
                --batch_size "$BSZ" \
                --write_out \
                --log_samples \
                --gen_kwargs temperature=0.7,top_p=0.8,top_k=20,do_sample=true,repetition_penalty=1.05
            ;;
        "ifeval")
            pip install vllm==0.8.5.post1
            cd xx/code/evalscope
            pip install -e .
            sh exe_eval_qiyi.sh --model-path "$CKPT" --datasets ifeval --max-tokens 2048 --output-dir "$OUTFILES"
            cd "$LM_EVAL_HARNESS_DIR" # Return to the lm-evaluation-harness directory
            ;;
        "Collie")
            mkdir -p "$OUTFILES" # Use -p to create parent directories if they don't exist
            cd /path/to/benchmark_nexus/manual/COLLIE
            python /path/to/benchmark_nexus/manual/COLLIE/eval.py \
                --model="$CKPT" \
                --output_path="$OUTFILES" \
                --tensor_parallel_size=8
            cd "$LM_EVAL_HARNESS_DIR" # Return to the lm-evaluation-harness directory
            ;;
        "hellaswag") # 新增 hellaswag 评估任务
             lm_eval --model hf \
                --model_args pretrained="$CKPT" \
                --tasks "hellaswag" \
                --num_fewshot 6 \
                --output_path "$OUTFILES" \
                --system_instruction "/no_think" \
                --batch_size "$BSZ" \
                --write_out \
                --log_samples
            ;;
        *)
            echo "Warning: Dataset '$dataset_name' is not recognized. Skipping."
            ;;
    esac
done

echo "Saving result"
last_component=$(basename "$OUT")
if [[ "$last_component" =~ ^checkpoint-[0-9]+$ ]]; then
    checkpoint_part="$last_component"
    path_to_model=$(dirname "$OUT")
    model_base_name=$(basename "$path_to_model")
    model_name="${model_base_name}/${checkpoint_part}"
    base_path=$(dirname "$path_to_model")
else
    model_name="$last_component"
    base_path=$(dirname "$OUT")
fi

python /path/to/benchmark_nexus/result2csv_lm.py --base_path "$base_path" --model_name "$model_name" --output_path "$OUT/result.csv"

# mv "$OUTFILES"/result.json "$OUTFILES"/results_.json-trust_remote_code \
#     --log_samples

# echo "Task: truthfulqa_mc2"
# # 只有truthfulqa是鸿羽本地运行lm-eval从hf_mirror拉下来的，自动处理的缓存文件，需要设置HF_HOME
# env HF_HOME='/path/to/benchmark/lm-evaluation-harness-0.4.8/lm_eval/datasets'
# OUTFILES=${OUT}/truthfulqa_mc2
# lm_eval --model hf \
#     --model_args pretrained=$CKPT,parallelize=True \
#     --tasks "truthfulqa_mc2" \
#     --num_fewshot 0 \
#     --output_path "$OUTFILES" \
#     --batch_size $BSZ \
#     --write_out \
#     -model_args pretrained=$CKPT,parallelize=True \
#     --tasks storycloze_2018 \
#     --num_fewshot 0 \
#     --output_path "$OUTFILES" \
#     --batch_size 1 \
#     --write_out \
#     --trust_remote_code \
#     --log_samples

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

