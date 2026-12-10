INPUT_PATH="" #pcache盘位置
RESULT_PATH=$INPUT_PATH/path/to/benchmark/result #结果保存的位置
NUM_GPUS=4

#!/bin/bash
. $INPUT_PATH/path/to/BridgeAlign/scripts/vars
source $CONDA_DIR/bin/activate
conda activate base

export HF_ENDPOINT=https://hf-mirror.com
export MKL_THREADING_LAYER=GNU

pip install vllm==0.8.5.post1
pip install glicko2
pip install gspread
pip install oauth2client
pip install anthropic
pip install google.generativeai
pip install firebase_admin
pip install trueskill

ensure_directory_exists() {
    local FILE_PATH="$1"
    if [ ! -d "$FILE_PATH" ]; then
        mkdir -p "$FILE_PATH"
        echo "Directory $FILE_PATH created."
    else
        echo "Directory $FILE_PATH already exists."
    fi
}

ensure_directory_exists $RESULT_PATH

echo "LongGenBench Evaluation start!"
cd $INPUT_PATH/path/to/benchmark/LongGenBench/Evalution
ensure_directory_exists $RESULT_PATH/LongGenBench/$MODEL_NAME
LongGenBenchPATH=$RESULT_PATH/LongGenBench/$MODEL_NAME

echo "Evaluate short version:"
SHORT_OUTPUT_FILE="$LongGenBenchPATH/temp/${MODEL_NAME}_maxlen16000.json"
python inference.py --model $MODEL_PATH --max_length 16000 --gpu $NUM_GPUS --input_file $INPUT_PATH/path/to/benchmark/LongGenBench/Dataset/Dataset_short.json --output_file $SHORT_OUTPUT_FILE

CSV_PATH="$LongGenBenchPATH/accuracy_results_long.csv"
python eval.py --data $SHORT_OUTPUT_FILE --csv $CSV_PATH --gpu $NUM_GPUS --judge_model_path xx/checkpoints/base/Llama-3.3-70B-Instruct

echo "Evaluate long version:"
LONG_OUTPUT_FILE="$LongGenBenchPATH/temp/${MODEL_NAME}_maxlen32000.json"
python inference.py --model $MODEL_PATH --max_length 32000 --gpu $NUM_GPUS --input_file $INPUT_PATH/path/to/benchmark/LongGenBench/Dataset/Dataset_long.json --output_file $LONG_OUTPUT_FILE

CSV_PATH="$LongGenBenchPATH/accuracy_results_long.csv"
python eval.py --data $LONG_OUTPUT_FILE --csv $CSV_PATH --gpu $NUM_GPUS --judge_model_path xx/checkpoints/base/Llama-3.3-70B-Instruct

echo "Statistic Result:"
python statistic.py --input_path "$LongGenBenchPATH/temp/" --output_path "$LongGenBenchPATH/result.json"
echo "LongGenBench Evaluation finish!"

echo "WritingBench Evaluation start!"
cd $INPUT_PATH/path/to/benchmark/WritingBench

python $INPUT_PATH/path/to/benchmark/WritingBench/annotate.py \
    --input_file_path $INPUT_PATH/path/to/benchmark/WritingBench/benchmark_query/benchmark_all.jsonl \
    --model_path $MODEL_PATH \
    --output_path $INPUT_PATH/path/to/benchmark/result/WritingBench/$MODEL_NAME/benchmark_all_annotated \

python $INPUT_PATH/path/to/benchmark/WritingBench/evaluate_benchmark.py \
  --evaluator critic \
  --query_criteria_file $INPUT_PATH/path/to/benchmark/WritingBench/benchmark_query/benchmark_all.jsonl \
  --input_file $INPUT_PATH/path/to/benchmark/result/WritingBench/$MODEL_NAME/benchmark_all_annotated \
  --output_file $INPUT_PATH/path/to/benchmark/result/WritingBench/$MODEL_NAME/critic.jsonl \
  --judge_model_path xx/checkpoints/base/WritingBench-Critic-Model-Qwen-7B

python $INPUT_PATH/path/to/benchmark/WritingBench/statistic.py \
    --input_annotate_path $INPUT_PATH/path/to/benchmark/result/WritingBench/$MODEL_NAME/benchmark_all_annotated \
    --input_result_path $INPUT_PATH/path/to/benchmark/result/WritingBench/$MODEL_NAME/critic.jsonl \
    --output_path $INPUT_PATH/path/to/benchmark/result/WritingBench/$MODEL_NAME/result.jsonl
echo "WritingBench Evaluation finish!"

#需要vllm测试的benchmark放在底下
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --port 8000 \
    --host "localhost" \
    --served-model-name "$MODEL_NAME" \
    --tensor-parallel-size=$NUM_GPUS \
    > "$RESULT_PATH/vllm.log" 2>&1 &

VLLM_PID=$!
echo "VLLM server started with PID: $VLLM_PID. Logs are in $RESULT_PATH/vllm.log"

wait_for_server() {
    local port=$1
    local host=$2
    local timeout_seconds=1800 # 等待30分钟，防止32b拉不起来
    local start_time=$(date +%s)

    echo "Waiting for VLLM server to be ready on $host:$port..." 
    echo -n "loading"

    while true; do

        if curl --output /dev/null --silent --fail "http://$host:$port/health"; then 
            echo "VLLM server API is responsive on $host:$port!"
            return 0
        fi

        current_time=$(date +%s)
        elapsed_time=$((current_time - start_time))

        if [ "$elapsed_time" -ge "$timeout_seconds" ]; then
            echo "Timeout: VLLM server did not start within $timeout_seconds seconds."
            echo "Please check $VLLM_LOG_FILE for errors."
            kill $VLLM_PID
            return 1
        fi
        
        echo -n "." 
        sleep 5    
    done
}

if ! wait_for_server 8000 "localhost"; then
    echo "Failed to start VLLM server or it timed out."
    exit 1
fi

echo "VLLM server is ready. Starting Evaluation."

echo "EQBench(v3) Evaluation start!"
cd /path/to/benchmark/eqbench3-main
EQBENCH_PATH=$RESULT_PATH/EQBench/$MODEL_NAME
ensure_directory_exists $EQBENCH_PATH
rm -rf eqbench3_runs.json
python eqbench3.py \
  --test-model $MODEL_NAME \
  --model-name $MODEL_NAME-demo-run \
  --judge-model claude-3.7-sonnet \
  --no-elo \
  --iterations 3
python statistic.py > $EQBENCH_PATH/result.json
echo "EQBench(v3) Evaluation finish!"

echo "Creative Writing Benchmark(v3) Evaluation start!"
cd $INPUT_PATH/path/to/benchmark/creative-writing-bench
ensure_directory_exists $RESULT_PATH/Creative-Writing-Benchmark/$MODEL_NAME
CWBENCHPATH=$RESULT_PATH/Creative-Writing-Benchmark/$MODEL_NAME
rm $RESULT_PATH/Creative-Writing-Benchmark/eval.log
rm elo_results.json
cp results/elo_results.json elo_results.json
python3 creative_writing_bench.py \
    --test-model $MODEL_NAME \
    --judge-model "claude-3.7-sonnet" \
    --runs-file "creative_bench_runs.json" \
    --creative-prompts-file "data/creative_writing_prompts_v3.json" \
    --run-id "my_model_run_10" \
    --threads 10 \
    --verbosity "DEBUG" \
    --no-elo \
    --iterations 3 >> $CWBENCHPATH/eval.log 

echo "Statistic Evaluation Result..."
python3 statistic.py --input_path $CWBENCHPATH/eval.log --output_path $CWBENCHPATH/result.json
echo "Creative Writing Benchmark(v3) Evaluation finish!"

echo "Judgemark(v2) Evaluation start!"
cd $INPUT_PATH/path/to/benchmark/Judgemark-v2
ensure_directory_exists $RESULT_PATH/Judgemark-V2/$MODEL_NAME
JUDGEMARKPATH=$RESULT_PATH/Judgemark-V2/$MODEL_NAME
python judgemark-v2.py \
  --judge-model $MODEL_NAME \
  --samples-file data/judgemark_v2.1_samples.json \
  --prompts-file data/judge_prompts.json \
  --runs-file $JUDGEMARKPATH/my_judgemark_runs.json \
  --threads 20 \
  --num-runs 1 \
  --save-raw-judge-output    
python statistic.py --input_path $JUDGEMARKPATH/my_judgemark_runs.json --model_name $MODEL_NAME --output_path $JUDGEMARKPATH/result.json
echo "Judgemark(v2) Evaluation finish!"

echo "BuzzBench Evaluation start!"
cd $INPUT_PATH/path/to/benchmark/BuzzBench
ensure_directory_exists $RESULT_PATH/BuzzBench/$MODEL_NAME
BUZZBENCHPATH=$RESULT_PATH/BuzzBench/$MODEL_NAME
python eval_new.py --eval_model_name $MODEL_NAME --output_path $BUZZBENCHPATH/result.json
echo "BuzzBench Evaluation finish!"
kill $VLLM_PID


















# echo "EQBench(v3) Evaluation start!"
# cd $INPUT_PATH/path/to/benchmark/EQ-Bench-V3.0
# ensure_directory_exists $RESULT_PATH/EQ-Bench-V3.0/$MODEL_NAME

# EQBENCHPATH=$RESULT_PATH/EQ-Bench-V3.0/$MODEL_NAME
# rm $EQBENCHPATH/eval.log
# #给定EQ-Bench的参数
# CONFIG_FILE_PATH=./config.cfg
# TMP_CONFIG_FILE=$(mktemp)
# trap 'rm -f "$TMP_CONFIG_FILE"' EXIT INT TERM
# if head -n -1 "$CONFIG_FILE_PATH" > "$TMP_CONFIG_FILE"; then
#     echo 'Get reserved content'
# else
#     echo "error (head -n -1)。"
#     exit 1
# fi
# NEW_LINE_FOR_CONFIG="myrun5, openai_api, $MODEL_NAME ,,,3,openai,,," #要执行的模型
# if echo "$NEW_LINE_FOR_CONFIG" >> "$TMP_CONFIG_FILE"; then
#     echo "Add new line"
# else
#     echo "error (echo new line>>$TMP_CONFIG_FILE)。"
#     exit 1
# fi

# if mv "$TMP_CONFIG_FILE" "$CONFIG_FILE_PATH"; then
#     echo "change config file successfully"
# else
#     echo "error to change config file"
#     exit 1
# fi
# trap - EXIT INT TERM

# python eq-bench.py --benchmarks eq-bench -v3 >> $EQBENCHPATH/eval.log
# python statistic.py --input_path $EQBENCHPATH/eval.log --output_path $EQBENCHPATH/result.json

# echo "EQBench(v3) Evaluation finish!"