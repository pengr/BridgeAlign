#!/bin/bash
. /path/to/BridgeAlign/scripts/vars
source $CONDA_DIR/bin/activate
conda activate base

# DSW Command
# ARCHS=(
# "lm-Sheared-LLaMA-1.3B-select_30B_tokens_by-uniform-sample_with_overall_score1.0"
# )

# 获取 GPU 数量
# num_gpus=${#ARCHS[@]}

# 创建一个函数来处理每个 arch
process_arch() {
    # arch="$1"
    steps_input="$1"
    ckpt_dir="$CKPT_DIR/DataSyn/sft/v2/sft_best_machine_qa_v2_qwen3_8b_base_distill_qwen3_nothink_all"
    linear_yml="$CODE_DIR/scripts/evaluation/linear.yml"
    temp_yml="$CODE_DIR/scripts/evaluation/tmp.yml"
    merge_output="$ckpt_dir/checkpoint-merge-${steps_input// /-}"

    # 合并 checkpoint-merge-${steps_input// /-} 模型, 手动选择3个step对应的checkpoint
    IFS=' ' read -r -a steps <<< "$steps_input"
    MODEL1="$ckpt_dir/checkpoint-${steps[0]}"
    MODEL2="$ckpt_dir/checkpoint-${steps[1]}"
    MODEL3="$ckpt_dir/checkpoint-${steps[2]}"
    
    # 生成填充后的配置文件
    sed -e "s#{{MODEL1}}#$MODEL1#g" \
        -e "s#{{MODEL2}}#$MODEL2#g" \
        -e "s#{{MODEL3}}#$MODEL3#g" \
        "$linear_yml" > "$temp_yml"
    # 运行 mergekit-yaml 命令, 合并模型, 然后删除临时创建的 yml
    mergekit-yaml "$temp_yml" "$merge_output"
    rm -f "$temp_yml"
    
}

# 主循环
# for (( i=0; i<${#ARCHS[@]}; i++ )); do
#     arch="${ARCHS[$i]}"
    
#     # 使每个arch在特定的GPU上运行
#     # CUDA_VISIBLE_DEVICES=$((i % num_gpus)) process_arch "$arch" "28000 29000 30000" &
#     CUDA_VISIBLE_DEVICES=0 process_arch "$arch" "4800 5400 6000" #&
# done
process_arch "4800 5400 6000"
# 等待所有后台进程完成
wait