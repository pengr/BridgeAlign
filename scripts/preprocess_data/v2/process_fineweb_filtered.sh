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
    # validation
    # test
    )

for FILE in "${FILES[@]}"; do
  echo Start processing $FILE...;
  find /path/to/data/DataSyn/Slimpajama-627B-v2/fineweb_filtered/${FILE}_fineweb_filtered_0.9/minhash/out/deduped_output -type f -name "*.jsonl.gz" -exec gunzip {} \;
  echo Successfully processed $FILE;
  python $CODE_DIR/code/preprocess_data/process_fineweb_filtered.py \
  --input $DATA_DIR/DataSyn/Slimpajama-627B-v2/fineweb_filtered/${FILE}_fineweb_filtered_0.9/minhash/out/deduped_output/*.jsonl \
  --output $DATA_DIR/DataSyn/Slimpajama-627B-v2/fineweb_filtered/${FILE}_fineweb_filtered_0.9/${FILE}_fineweb_filtered_90.jsonl \
  --json \
  --num_workers 16
done