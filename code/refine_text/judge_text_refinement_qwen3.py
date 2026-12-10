import os
import re
import time
import socket
import argparse
import functools
from vllm import LLM, SamplingParams
from datasets import load_from_disk, load_dataset, concatenate_datasets
from tqdm import tqdm
from transformers import AutoTokenizer
import json
import random
import numpy as np
import torch

def fix_seed(seed=42):
    assert isinstance(seed, int)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def load_prompt(prompt_path):
    with open(prompt_path, 'r') as file:
        return file.read()

def save_to_json(dataset, output_path, ignore_columns=None):
    if ignore_columns is None:
        ignore_columns = []
    
    data_list = []
    for item in dataset:
        filtered_item = {k: v for k, v in item.items() if k not in ignore_columns}
        data_list.append(filtered_item)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)


def re_text_josn(input_text):
    # 使用正则表达式匹配 "Score":\s*数字
    pattern = r'"Score"\s*:\s*(\d+(?:\.\d+)?)'
    match = re.search(pattern, input_text)
    
    if match:
        # 返回匹配到的数字值和True
        return match.group(1), True
    else:
        print(input_text)
        return -1, False

def extract_text(input_text):
    start_index = input_text.find('{')
    if start_index != -1:
        end_index = input_text.find('}', start_index)
    else:
        return -1, False
    if start_index != -1 and end_index != -1 and start_index < end_index:
        json_str = input_text[start_index:end_index + 1]
    else:
        return -1, False
    try:
        score = json.loads(json_str)['Score']
        if isinstance(score, (int, float)): # 如果score本身就是数值类型
            return float(score), True
        try:  # 如果score是其他类型，尝试转换为float
            return float(score), True
        except (ValueError, TypeError):
            return -1, False
    except:
        try:
            return re_text_josn(json_str)
        except:
            return -1, False


def inference_worker(args, tokenizer, llm, prompt, system_prompt, sampling_params, examples):
    ## common use 
    chat_texts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": prompt.replace("{text}", text).replace("{refined text}", refined_text)}],
            tokenize=False,
            add_generation_prompt=True                   # 若为True, 则无需手动设置格式化对话的模板,省掉chat_template=TEMPLATE
        )
        for text, refined_text in zip(examples[args.input_field],examples[args.input_field1])
    ]                           
    outputs = llm.generate(chat_texts, sampling_params)  # generate output
    output_texts, output_ext_texts = [], []
    for output in outputs:
        text = output.outputs[0].text.strip()
        try:
            text = text.split("</think>\n\n")[1]
        except IndexError:
            print("=======Qwen3-8b=============\n")
            print(text)
            print("=========END================\n")
            text = ""
        ext_text, post_bool = extract_text(text)
        output_texts.append(text)
        output_ext_texts.append(float(ext_text))
    examples[f"{args.output_field}_score"] = output_ext_texts
    examples[f"{args.output_field}_response"] = output_texts
    return examples

def main(args):
    fix_seed(args.seed)
    # if os.path.exists(args.output_path):
    #     print(f"{args.output_path} already exists. Skipping inference.")
    #     return

    print(f"Loading '{args.input_path}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input_path, split="train", num_proc=16)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path) for path in tqdm(args.input_path)
        ])
    print(f"Loaded '{args.input_path}'")
    print(len(dataset))

    # Initialize tokenizer for tokenizer.apply_chat_template
    prompt, system_prompt = load_prompt(args.prompt_path), load_prompt(args.system_prompt_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left", use_fast=args.use_fast)
    # Initialize LLM based on assigned gpu_id
    print(f"Loading '{args.model_name_or_path}'...")
    if args.gpu_rank: os.environ['CUDA_VISIBLE_DEVICES'] = ",".join(map(str, args.gpu_rank))
    # Add retry logic when countering network error
    for attempt in range(3):
        try:
            llm = LLM(model=args.model_name_or_path, 
                    tokenizer=args.model_name_or_path, 
                    dtype='auto',                                    # 默认参数，调用LLM config.json文件中的`torch_dtype`, 也即'bfloat16'
                    trust_remote_code=True,                          # 默认为False，对速度无影响
                    tensor_parallel_size=torch.cuda.device_count(),  # 修改为当前机器CUDA数，将模型的层拆分到到多个GPU来运行，便于大LLM加载，并非运行多个完整模型
                    enable_chunked_prefill=False,                    # 默认为False，llama3.1不支持启用分块预填充。模型加载时分块处理可能提高效率或减少内存使用。
                    enforce_eager=args.enforce_eager,                # 修改为True，加速无用，cuda graph和直接执行混合
                    # disable_log_requests=False,                    # vllm.LLM()没有这个参数，加速无用
                    # enable_prefix_caching=True,                    # 默认参数，加速无用
                    gpu_memory_utilization=args.gpu_memory_utilization,  # 修改为0.93，默认为0.9, 加速无用
                    # pipeline_parallel_size=2,                      # 单节点不适用，加速无用，设定流水线并行（Pipeline Parallelism）的阶段数量为4，以提高并行计算能力。
                    # disable_custom_all_reduce=True,                # 修改为True，加速无用，禁用分布式训练过程中梯度汇聚（all-reduce）的实现方式，防止多卡通信测试
                    # max_model_len=8192,                            # 修改为8192，加速无用
            )
            break
        except socket.gaierror:
            if attempt < 2:
                time.sleep(5)
            else:
                raise   
    print(f"Loaded '{args.model_name_or_path}'...")

    # Pass the default decoding hyperparameters, 无需显式指定 stop_token_ids，llm.generate() 会自动根据模型的 generation.config 处理生成过程
    sampling_params = SamplingParams(n=args.n,
                                     best_of=args.best_of,
                                     presence_penalty=args.presence_penalty,
                                     frequency_penalty=args.frequency_penalty,
                                     repetition_penalty=args.repetition_penalty,
                                     temperature=args.temperature,
                                     top_p=args.top_p,
                                     top_k=args.top_k,
                                     seed=args.seed, 
                                    #  length_penalty=args.length_penalty,
                                    #  stop_token_ids=args.stop_token_ids,
                                    #  stop_token_ids=[92],
                                     stop=["\n\"\n}"],
                                     max_tokens=args.max_tokens,
                                     min_tokens=args.min_tokens,
                                     logprobs=args.logprobs
                                     )
    start_time = time.time()
    print(f"Start inferencing shard {args.shard[1]}")
    
    if not args.debug_prompt:
        dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)
        dataset = dataset.shard(args.shard1[0], args.shard1[1], contiguous=True)
    else:
        # 从数据全集中每个索引区间抽取取一部分，组成1000个句子，进行debug_prompt
        num_segments = len(dataset) // 1000 + 1
        sampled_indices = []
        for i in range(num_segments):
            start_idx = i * (len(dataset) // num_segments)
            end_idx = (i + 1) * (len(dataset) // num_segments)
            segment_indices = list(range(start_idx, min(end_idx, len(dataset))))
            sampled_indices.extend(random.sample(segment_indices, min(1000 // num_segments, len(segment_indices))))
        dataset = dataset.select(sampled_indices)

    inferenced_dataset= dataset.map(
        functools.partial(inference_worker, args, tokenizer, llm, prompt, system_prompt, sampling_params),
        batched=True,
        batch_size=args.batch_size,
        remove_columns=args.remove_column_names,
        num_proc=1,
    )
    print(f"Finished inferencing in {time.time() - start_time:.2f}s")

    filtered_dataset = inferenced_dataset.filter(
        lambda x: x["refined_judge_score"] >= args.judge_score,
        num_proc=16,
    )

    print(f"Saving to '{args.output_path}'...")
    if args.save_format == 'arrow':          # 使用原有的 arrow 格式保存
        os.makedirs(args.output_path, exist_ok=True)
        filtered_dataset.save_to_disk(args.output_path, num_proc=args.save_workers)
        print(f"Saved to '{args.output_path}' in arrow format")
    elif args.save_format == 'json':         # 保存为 JSON 格式
        json_path = args.output_path + '.json' if not args.output_path.endswith('.json') else args.output_path
        save_to_json(filtered_dataset, json_path, args.ignore_columns)
        print(f"Saved to '{json_path}' in JSON format")
    else:
        raise ValueError(f"Unsupported save format: {args.save_format}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone (single-node & multi-GPU) vllm inference")
    ## Path and Field
    parser.add_argument('--model_name_or_path', type=str, help='model and tokenizer path.')
    parser.add_argument("--input_path", type=str, nargs="+", help="input data path.")
    parser.add_argument('--output_path', type=str, help='standalone inferenced data path.')
    parser.add_argument('--prompt_path', type=str, default='prompt path.')
    parser.add_argument('--system_prompt_path', type=str, default='sysetm prompt path.')
    parser.add_argument("--input_field", type=str, default="text", help="Input Field in the dataset.")
    parser.add_argument("--input_field1", type=str, default="refined_text", help="Input Field in the dataset.")
    parser.add_argument("--output_field", type=str, default="llm_response", help="Output Field in the dataset.")
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    ## Infernece Parameter
    parser.add_argument('--n', default=1, type=int, help='Number of output sequences to return for the given prompt.')
    parser.add_argument('--best_of', default=None, type=int, help='Number of output sequences that are generated from the prompt.')
    parser.add_argument('--presence_penalty', default=0.0, type=float, help='Float that penalizes new tokens based on whether they appear in the generated text so far.')
    parser.add_argument('--frequency_penalty', default=0.0, type=float, help='Float that penalizes new tokens based on their frequency in the generated text so far.')
    parser.add_argument('--repetition_penalty', default=1.0, type=float, help='Float that penalizes new tokens based on their frequency in the generated text so far.')
    parser.add_argument('--temperature', default=0.0, type=float, help='generation temperature')
    parser.add_argument('--top_p', default=1.0, type=float, help='Cumulative probability of the top tokens to consider.')
    parser.add_argument('--top_k', default=-1, type=int, help='the number of top tokens to consider.')
    parser.add_argument('--seed', default=None, type=int, help='seed size')
    # parser.add_argument('--length_penalty', default=1.0, type=float, help='Float that penalizes their length frequency in the generated text so far.')
    # parser.add_argument('--stop_token_ids', default=None, type=list, help='List of tokens that stop the generation when they are generated.')
    parser.add_argument('--max_tokens', default=16, type=int, help='Maximum number of output tokens.')
    parser.add_argument('--min_tokens', default=0, type=int, help='Minmun number of output tokens.')
    parser.add_argument('--logprobs', default=None, type=int, help='Number of log probabilities to return per output token.')
    parser.add_argument("--enforce_eager", action="store_true", help="enable eager.")
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9, help='Fraction of GPU memory to be used for the model execution.')
    ## Others
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size for the map function.") ## 直接选择数据集全集最快 
    parser.add_argument('--save_workers', default=1, type=int, help='number of huggingface save processes')
    parser.add_argument("--use_fast", action="store_true", help="Use fast tokenizer.")
    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove.")
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--shard1", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--gpu_rank", type=int, nargs="+", default=None, help="Assigned CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--debug_prompt", action="store_true", help="Debugging prompt options.")
    parser.add_argument("--save_format", type=str, choices=['arrow', 'json'], default='arrow', help="Format to save the dataset (arrow or json)" )
    parser.add_argument("--ignore_columns", type=str, nargs="+", default=None, help="Columns to ignore when saving to JSON" )
    parser.add_argument("--judge_score", type=float, default=None, help="Filter out examples with scores less than this value")
    args = parser.parse_args()
    main(args)