#!/bin/bash
. $CODE_DIR/scripts/vars
source $CONDA_DIR/bin/activate
conda activate base

# huggingface缓存languageDetector文件("ft176" or "glotlid”)
# /root/.cache/huggingface/assets/datatrove/lid/ft176/https:__dl.fbaipublicfiles.com_fasttext_supervised-models_lid.176.bin
# /root/.cache/huggingface/assets/datatrove/lid/glotlid/cis-lmu_glotlid_model_v3.bin

pip uninstall datatrove # 0.3.0
pip install datatrove # 0.5.0
pip install fasttext
pip install fasttext-numpy2-wheel
pip install spacy
mkdir -p /root/.cache/huggingface/assets/datatrove/lid/ft176
cp /path/to/checkpoints/base/ft176/lid.176.bin /root/.cache/huggingface/assets/datatrove/lid/ft176/https:__dl.fbaipublicfiles.com_fasttext_supervised-models_lid.176.bin
touch /root/.cache/huggingface/assets/datatrove/lid/ft176/https:__dl.fbaipublicfiles.com_fasttext_supervised-models_lid.176.bin.completed
ls /root/.cache/huggingface/assets/datatrove/lid/ft176
export NLTK_DATA=/path/to/data/base/nltk_data

FILES=(  "test" 
# "validation"
)

# for FILE in "${FILES[@]}"; do
#     python $CODE_DIR/code/datatrove/fineweb_arrow.py \
#     --input $DATA_DIR/DataSyn/Slimpajama-627B-v2/preprocessed/${FILE}_preprocessed/*.arrow \
#     --output $DATA_DIR/DataSyn/Slimpajama-627B-v2/fineweb_filtered/${FILE}_fineweb_filtered_0.9 \
#     --tokenizer $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct/tokenizer.json \
#     --languages "en" \
#     --language_threshold 0.65 \
#     --backend "ft176"
# done

####最合适！
for FILE in "${FILES[@]}"; do
    python $CODE_DIR/code/datatrove/fineweb_arrow.py \
    --input $DATA_DIR/DataSyn/Slimpajama-627B-v2/preprocessed/${FILE}_preprocessed/*.arrow \
    --output $DATA_DIR/DataSyn/Slimpajama-627B-v2/fineweb_filtered/${FILE}_fineweb_filtered_0.9 \
    --tokenizer $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct/tokenizer.json \
    --languages "en" \
    --language_threshold 0.9 \
    --backend "ft176"
done

# for FILE in "${FILES[@]}"; do
#     python $CODE_DIR/code/datatrove/fineweb_arrow.py \
#     --input $DATA_DIR/DataSyn/Slimpajama-627B-v2/preprocessed/${FILE}_preprocessed/*.arrow \
#     --output $DATA_DIR/DataSyn/Slimpajama-627B-v2/fineweb_filtered/${FILE}_fineweb_filtered_0.99 \
#     --tokenizer $HUANAN_NAS_CKPT_DIR/base/Llama-3.3-70B-Instruct/tokenizer.json \
#     --languages "en" \
#     --language_threshold 0.99 \
#     --backend "ft176"
# done