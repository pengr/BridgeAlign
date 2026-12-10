import os
import time
import socket
import argparse
import functools
from typing import List
from vllm import LLM, SamplingParams
from datasets import load_from_disk, load_dataset, concatenate_datasets
from tqdm import tqdm
from transformers import AutoTokenizer
import json
import re
import random
import numpy as np
import torch

SCORE_REQUIREMENTS = {
    'readability': {'min_score': 5, 'scores': [
        'Grammar, Punctuation, and Spelling',
        'Logical Coherence and Fluency', 
        'Content Accuracy',
        'Domain Relevance'
    ]},
    'applicability': {'min_score': 5, 'scores': [
        'Tone and Expression',
        'Genre Focus',
        'Vocabulary Richness',
        'Knowledge Depth and Breadth'
    ]},
    'advancement': {'min_score': 4, 'scores': [
        'Literary Diversity',
        'Theme Exploration Depth',
        'Humanities Creativity',
        'Emotional Expression'
    ]},
}

# 定义权重
weights = {
    'a': 0.5,
    'b': 1.0,
    'c': 1.5
}

# 定义必需的键名
required_keys = {
    'Grammar, Punctuation, and Spelling',
    'Logical Coherence and Fluency',
    'Content Accuracy',
    'Domain Relevance',
    'Tone and Expression',
    'Genre Focus',
    'Literary Diversity',
    'Vocabulary Richness',
    'Knowledge Depth and Breadth',
    'Theme Exploration Depth',
    'Humanities Creativity',
    'Emotional Expression'
}

error = 0
score_count = {}

# 定义打分策略
def score_data(data):
    scores = {}
    global error
    # 匹配键名并获取分数
    for key, value in data.items():
        try:
            if key.lower().startswith('grammar'):
                if isinstance(value['score'], (int, float)):
                    scores['Grammar, Punctuation, and Spelling'] = value['score']
            elif key.lower().startswith('logical'):
                if isinstance(value['score'], (int, float)):
                    scores['Logical Coherence and Fluency'] = value['score']
            elif key.lower().startswith('content'):
                if isinstance(value['score'], (int, float)):
                    scores['Content Accuracy'] = value['score']
            elif key.lower().startswith('domain'):
                if isinstance(value['score'], (int, float)):
                    scores['Domain Relevance'] = value['score']
            elif key.lower().startswith('tone'):
                if isinstance(value['score'], (int, float)):
                    scores['Tone and Expression'] = value['score']
            elif key.lower().startswith('genre') and len(key) > 6:
                if isinstance(value['score'], (int, float)):
                    scores['Genre Focus'] = value['score']
            elif key.lower().startswith('literary'):
                if isinstance(value['score'], (int, float)):
                    scores['Literary Diversity'] = value['score']
            elif key.lower().startswith('vocabulary'):
                if isinstance(value['score'], (int, float)):
                    scores['Vocabulary Richness'] = value['score']
            elif key.lower().startswith('knowledge'):
                if isinstance(value['score'], (int, float)):
                    scores['Knowledge Depth and Breadth'] = value['score']
            elif key.lower().startswith('theme'):
                if isinstance(value['score'], (int, float)):
                    scores['Theme Exploration Depth'] = value['score']
            elif key.lower().startswith('humanities'):
                if isinstance(value['score'], (int, float)):
                    scores['Humanities Creativity'] = value['score']
            elif key.lower().startswith('emotional'):
                if isinstance(value['score'], (int, float)):
                    scores['Emotional Expression'] = value['score']
        except:
            print(data)
            error += 1
            return -1
    
    # 检查是否缺少必需的键名或值不是数字
    missing_keys = required_keys - set(scores.keys())
    if missing_keys:
        print(missing_keys)
        error += 1
        return -1
    
    # 低分直接筛选成0分
    if scores.get('Grammar, Punctuation, and Spelling', 0) <= 2:
        return 0
    if scores.get('Logical Coherence and Fluency', 0) <= 2:
        return 0
    if scores.get('Content Accuracy', 0) <= 2:
        return 0
    if scores.get('Domain Relevance', 0) <= 2:
        return 0

    # 计算加权得分
    weighted_score = (
        weights['a'] * (
            scores.get('Grammar, Punctuation, and Spelling', 0) + 
            scores.get('Logical Coherence and Fluency', 0) +
            scores.get('Content Accuracy', 0) +
            scores.get('Domain Relevance', 0)
        ) +
        weights['b'] * (
            scores.get('Tone and Expression', 0) + 
            scores.get('Genre Focus', 0) +
            scores.get('Vocabulary Richness', 0) +
            scores.get('Knowledge Depth and Breadth', 0)
        ) +
        weights['c'] * (
            scores.get('Literary Diversity', 0) +
            scores.get('Theme Exploration Depth', 0) +
            scores.get('Humanities Creativity', 0) +
            scores.get('Emotional Expression', 0)
        )
    )
    
    return weighted_score

def extract_llmresponse(llmresponse_text):
    # 定义固定的JSON格式
    fixed_format = {
        "Grammar, Punctuation, and Spelling": {
            "score": None,
            "reason": ""
        },
        "Logical Coherence and Fluency": {
            "score": None,
            "reason": ""
        },
        "Content Accuracy": {
            "score": None,
            "reason": ""
        },
        "Domain Relevance": {
            "score": None,
            "reason": ""
        },
        "Literary Diversity": {
            "score": None,
            "reason": ""
        },
        "Vocabulary Richness": {
            "score": None,
            "reason": ""
        },
        "Knowledge Depth and Breadth": {
            "score": None,
            "reason": ""
        },
        "Theme Exploration Depth": {
            "score": None,
            "reason": ""
        },
        "Humanities Creativity": {
            "score": None,
            "reason": ""
        },
        "Genre": "",
        "Tone and Expression": {
            "score": None,
            "reason": ""
        },
        "Emotional Expression": {
            "score": None,
            "reason": ""
        },
        "Genre Focus": {
            "score": None,
            "reason": ""
        }
    }
    
    # 遍历每个键，并尝试从llmresponse_text中提取score和reason
    for key in fixed_format:
        if isinstance(fixed_format[key], dict):
            score_start = llmresponse_text.find(f'"{key}":')
            if score_start != -1:
                score_start = llmresponse_text.find('"score":', score_start)
                if score_start != -1:
                    score_start += len('"score":')
                    score_end = llmresponse_text.find(',', score_start)
                    if score_end == -1:
                        score_end = llmresponse_text.find('}', score_start)
                    score_str = llmresponse_text[score_start:score_end].strip()
                    try:
                        fixed_format[key]['score'] = int(score_str)
                    except: # <fix>
                        fixed_format[key]['score'] = None
                else:
                    continue
                reason_start = llmresponse_text.find('"reason":', score_end)
                if reason_start != -1:
                    reason_start += len('"reason":')
                    reason_end = llmresponse_text.find('}', reason_start)
                    if reason_end == -1:
                        reason_end = llmresponse_text.find('}', reason_start)
                    fixed_format[key]['reason'] = llmresponse_text[reason_start:reason_end].strip().strip('"')
        else:
            genre_start = llmresponse_text.find(f'"{key}":')
            if genre_start != -1:
                genre_start += len(f'"{key}"')
                genre_start = llmresponse_text.find('"', genre_start + 1)
                genre_end = llmresponse_text.find('"', genre_start + 1)
                if genre_end != -1:
                    fixed_format[key] = llmresponse_text[genre_start:genre_end].strip().strip('"')
    
    return fixed_format
    
def check_data(data):
    if isinstance(data, dict): 
        for key, values in data.items():
            if isinstance(values, dict):
                if "score" in values.keys():
                    if not isinstance(values['score'], (int, float)):
                        print("\n[log]:"+key+"_Score is not a number")
                        raise ValueError("Score is not a number")
                if key == "Genre" and len(values) != 1:
                    raise ValueError("Genre error!")
                if key != "Genre" and len(values) != 2:
                    raise ValueError("Number of keys error!")
    return data    
    
def extract_score(args, examples):
    json_data = []
    weighted_score = []
    for text_sample in tqdm(examples[args.output_field]):
        # 提取llm_response中的JSON部分
        try:
            text_sample = text_sample.split("</think>\n\n")[1]
        except IndexError:
            print("=======Qwen3-8b=============\n")
            print(text_sample)
            print("=========END================\n")
            text_sample = ""
        json_match = re.search(r'\{.*\}', text_sample, re.DOTALL)
        if json_match:
            start_index = text_sample.find('{')
            end_index = text_sample.rfind('}')
            if start_index != -1 and end_index != -1 and start_index < end_index:
                json_str = text_sample[start_index:end_index + 1]
                try:
                    s_data = check_data(json.loads(json_str))
                except (json.JSONDecodeError, ValueError):
                    s_data = extract_llmresponse(json_str)
            else:
                s_data = {}
            json_data.append(s_data)
            weighted_score.append(score_data(s_data))
        else:
            print("No JSON data found in the text sample.")
            json_data.append({})
            weighted_score.append(-1)

    examples[args.output_field] = json_data
    examples[args.field_score] = weighted_score
    return examples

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

def clean_json_string(json_str):
    # 移除或替换控制字符
    json_str = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', json_str)
    return json_str

def inference_worker(args, tokenizer, llm, prompt, system_prompt, sampling_params, examples):
    ## common use
    if args.input_field == 'text':
        # the original text
        chat_texts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt.replace("{text}", text).replace("{Domain}", domain)}],
                #  {"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True                   # 若为True, 则无需手动设置格式化对话的模板,省掉chat_template=TEMPLATE
            )
            for text, domain in zip(examples[args.input_field], examples["domain"])
        ]   
    else:
        examples[args.input_field + "_length"] = [len(tokenizer(extract_answer(text), truncation=False, add_special_tokens=False).input_ids) for text in examples[args.input_field]]
        chat_texts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt.replace("{text}", extract_answer(text)).replace("{Domain}", domain)}],
                #  {"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True                   # 若为True, 则无需手动设置格式化对话的模板,省掉chat_template=TEMPLATE
            )
            for text, domain in zip(examples[args.input_field], examples["domain"])
        ]                                                    # prepare chat texts
    outputs = llm.generate(chat_texts, sampling_params)  # generate output
    outputs = [output.outputs[0].text.strip() for output in outputs]
    examples[args.output_field] = outputs
    return examples
    # return extract_score(args, examples)

def extract_answer(input_text):
    start_index = input_text.find('{')
    end_index = input_text.rfind('}')
    if start_index == -1:
        return input_text
    elif start_index != -1 and end_index != -1 and start_index < end_index:
        json_str = clean_json_string(input_text[start_index:end_index + 1])
    elif start_index != -1 and end_index==-1:
        json_str = clean_json_string(input_text[start_index:]+'"}')
    else:
        return input_text
    try:
        return json.loads(json_str)['text']
    except:
        try:
            return re_text_josn(json_str)
        except:
            print(json_str)
            return json_str

def re_text_josn(input_text):
    prex = "{\"text\": \""
    if input_text.find(prex) != -1:
        pre = input_text.split(prex)[1]
        post = pre.split("\"}")[0]
        return post
    else:
        print(input_text)
        return input_text

def main(args):
    fix_seed(args.seed)

    if os.path.exists(args.output_path):
        print(f"{args.output_path} already exists. Skipping inference.")
        return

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
   
    inferenced_dataset = dataset.map(
        functools.partial(inference_worker, args, tokenizer, llm, prompt, system_prompt, sampling_params),
        batched=True,
        batch_size=args.batch_size,
        remove_columns=args.remove_column_names,
        num_proc=1,
    )

    inferenced_dataset= inferenced_dataset.map(
        functools.partial(extract_score, args),
        batched=True,
        batch_size=args.batch_size,
        remove_columns=args.remove_column_names,
        num_proc=16,
    )
    inferenced_dataset = inferenced_dataset.filter(
        lambda x: x[args.field_score] != -1,
        num_proc=16,
        desc="Filtering Error examples",
    )

    print(f"Saving to '{args.output_path}'...")
    if args.save_format == 'arrow':          # 使用原有的 arrow 格式保存
        os.makedirs(args.output_path, exist_ok=True)
        inferenced_dataset.save_to_disk(args.output_path, num_proc=args.save_workers)
        print(f"Saved to '{args.output_path}' in arrow format")
    elif args.save_format == 'json':         # 保存为 JSON 格式
        json_path = args.output_path + '.json' if not args.output_path.endswith('.json') else args.output_path
        save_to_json(inferenced_dataset, json_path, args.ignore_columns)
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
    parser.add_argument("--output_field", type=str, default="llm_response", help="Output Field in the dataset.")
    parser.add_argument("--field_score", type=str, default="field_score", help="Score Field in the dataset.")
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
    args = parser.parse_args()
    main(args)