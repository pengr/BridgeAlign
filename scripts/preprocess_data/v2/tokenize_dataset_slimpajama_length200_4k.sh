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
    validation
    test
    )
# 总文件数，分配给每个集群节点处理的文件数，计算所需节点数（若不能整除则额外加一个节点）
total_files=${#FILES[@]}
FILES_PER_NODE=1
num_nodes=$((total_files / FILES_PER_NODE))
if (( total_files % FILES_PER_NODE != 0 )); then
  num_nodes=$((num_nodes + 1))
fi

for ((i=0; i<num_nodes; i++)); do
    start_index=$((i * FILES_PER_NODE))
    FILES_TO_PROCESS=("${FILES[@]:start_index:FILES_PER_NODE}")
    
    # 构建要传递给 --command 参数的脚本内容
    command_script="mount -t nfs -o vers=3,nolock,proto=tcp,rsize=1048576,wsize=1048576,hard,timeo=600,retrans=2,noresvport 29f554b4b0-mfy30.cn-shenzhen.nas.aliyuncs.com:/ xx;
mkdir /wulan; mount -t nfs -o vers=3,nolock,proto=tcp,rsize=1048576,wsize=1048576,hard,timeo=600,retrans=2,noresvport 29125a4a893-jvh41.cn-wulanchabu.nas.aliyuncs.com:/ /wulan;
. /path/to/BridgeAlign/scripts/vars;
source $CONDA_DIR/bin/activate;
conda activate base;"
    for FILE in "${FILES_TO_PROCESS[@]}"; do
        # 动态构建执行命令
        command_script+="
python $CODE_DIR/code/preprocess_data/tokenize_dataset_v2.py \
--input $DATA_DIR/base/SlimPajama-627B/org/${FILE}.jsonl \
--output $DATA_DIR/DataSyn/Slimpajama-627B-v2/preprocessed/${FILE}_preprocessed \
--tokenizer $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct \
--use_fast \
--input_field "text" \
--tokens_field "input_ids" \
--length_field "length" \
--max_length 4096 \
--min_length 200 \
--num_workers 16 \
--batch_size 4096 \
--overlap 0  \
--json \
--dataset_type "slimpajama" \
--keep_sources "RedPajamaCommonCrawl" "RedPajamaC4" "RedPajamaBook" "RedPajamaArXiv" "RedPajamaWikipedia";"
    done

done