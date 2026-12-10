MODEL_NAME='pldpo-v3'
MODEL_PATH='xx/checkpoints/DataSyn/rl/alignment_pldpo_model_v3/checkpoint-1353'
export CUDA_VISIBLE_DEVICES='0,1,2,3'

MODEL_NAME=$MODEL_NAME MODEL_PATH=$MODEL_PATH bash /path/to/BridgeAlign/scripts/en/evaluation/all_benchmark/evaluate_all_benchmark.sh