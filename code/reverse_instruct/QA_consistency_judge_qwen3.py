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

# def clean_json_string(json_str):
#     json_str = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', json_str)
#     return json_str

# def extract_text_content(input_text):
#     start_index = input_text.find('{')
#     end_index = input_text.rfind('}')
    
#     if start_index != -1 and end_index != -1 and start_index < end_index:
#         json_str = clean_json_string(input_text[start_index:end_index + 1])
#         try:
#             return json.loads(json_str)['refined_text']
#         except:
#             text_match = re.search(r'"refined_text":\s*"([^"]*)"', json_str)
#             if text_match:
#                 return text_match.group(1)
#     return input_text

# def extract_generate_text_content(input_text):
#     start_index = input_text.find('{')
#     end_index = input_text.rfind('}')
    
#     if start_index != -1 and end_index != -1 and start_index < end_index:
#         json_str = clean_json_string(input_text[start_index:end_index + 1])
#         try:
#             return json.loads(json_str)['reverse_text_best']
#         except:
#             text_match = re.search(r'"reverse_text_best":\s*"([^"]*)"', json_str)
#             if text_match:
#                 return text_match.group(1)
#     return input_text

# def extract_ins_content(input_text):
#     start_index = input_text.find('{')
#     end_index = input_text.rfind('}')
    
#     if start_index != -1 and end_index != -1 and start_index < end_index:
#         json_str = clean_json_string(input_text[start_index:end_index + 1])
#         try:
#             return json.loads(json_str)['reverse_instruct_best']
#         except:
#             text_match = re.search(r'"reverse_instruct_best":\s*"([^"]*)"', json_str)
#             if text_match:
#                 return text_match.group(1)
#     return input_text


def inference_worker(args, tokenizer, llm, prompt, system_prompt, sampling_params, examples):

    for text, ins, generated_text in zip(examples[args.text_field], examples[args.instrcution_field], examples[args.reverse_text_field]):
        print(prompt.replace("{text}", text).replace("{reverse_instructions}", ins).replace("{generated_text}", generated_text))
        break
    chat_texts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt},
             {"role": "user", "content": prompt.replace("{text}", text).replace("{reverse_instructions}", ins).replace("{generated_text}", generated_text)}],
            tokenize=False,
            add_generation_prompt=True
        )
        for text, ins, generated_text in zip(examples[args.text_field], examples[args.instrcution_field], examples[args.reverse_text_field])

    ]                                                    # prepare chat texts
    outputs = llm.generate(chat_texts, sampling_params)  # generate output
    output_list = []
    for output in outputs:
        text = output.outputs[0].text.strip()
        try:
            out = text.split("</think>\n\n")[1]
        except IndexError:
            print("=======Qwen3-8b=============\n")
            print(text)
            print("=========END================\n")
            out = ""
        output_list.append(out)
    # examples[args.output_field] = [output.outputs[0].text.strip() for output in outputs]
    examples[args.output_field] = output_list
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

    prompt, system_prompt = load_prompt(args.prompt_path), load_prompt(args.system_prompt_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, padding_side="left", use_fast=args.use_fast)

    print(f"Loading '{args.model_name_or_path}'...")
    if args.gpu_rank: os.environ['CUDA_VISIBLE_DEVICES'] = ",".join(map(str, args.gpu_rank))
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

    sampling_params = SamplingParams(n=args.n,
                                     best_of=args.best_of,
                                     presence_penalty=args.presence_penalty,
                                     frequency_penalty=args.frequency_penalty,
                                     repetition_penalty=args.repetition_penalty,
                                     temperature=args.temperature,
                                     top_p=args.top_p,
                                     top_k=args.top_k,
                                     seed=args.seed, 
                                     max_tokens=args.max_tokens,
                                     min_tokens=args.min_tokens,
                                     logprobs=args.logprobs
                                     )
    start_time = time.time()
    print(f"Start inferencing shard {args.shard[1]}")

    inferenced_dataset = dataset.map(
        functools.partial(inference_worker, args, tokenizer, llm, prompt, system_prompt, sampling_params),
        batched=True,
        batch_size=args.batch_size,
        # batch_size = len(dataset),
        remove_columns=args.remove_column_names,
        num_proc=1,
        keep_in_memory=True,
        cache_file_name=None
    )
    print(f"Finished inferencing in {time.time() - start_time:.2f}s")
    inferenced_dataset = inferenced_dataset.filter(
        lambda x: len(x[args.output_field])>0,
        num_proc=16
    )
    print(f"Saving to '{args.output_path}'...")
    if args.save_format == 'arrow':
        os.makedirs(args.output_path, exist_ok=True)
        inferenced_dataset.save_to_disk(args.output_path, num_proc=args.save_workers)
        print(f"Saved to '{args.output_path}' in arrow format")
    elif args.save_format == 'json':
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
    parser.add_argument("--text_field", type=str, default="text", help="Input Field in the dataset.")
    parser.add_argument("--instrcution_field", type=str, default="text", help="Instruction Field in the dataset.")
    parser.add_argument("--reverse_text_field", type=str, default="text", help="Reverse Text Field in the dataset.")

    parser.add_argument("--output_field", type=str, default="llm_response", help="Output Field in the dataset.")
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    ## Inference Parameter
    parser.add_argument('--n', default=1, type=int, help='Number of output sequences to return for the given prompt.')
    parser.add_argument('--best_of', default=None, type=int, help='Number of output sequences that are generated from the prompt.')
    parser.add_argument('--presence_penalty', default=0.0, type=float, help='Float that penalizes new tokens based on whether they appear in the generated text so far.')
    parser.add_argument('--frequency_penalty', default=0.0, type=float, help='Float that penalizes new tokens based on their frequency in the generated text so far.')
    parser.add_argument('--repetition_penalty', default=1.0, type=float, help='Float that penalizes new tokens based on their frequency in the generated text so far.')
    parser.add_argument('--temperature', default=0.0, type=float, help='generation temperature')
    parser.add_argument('--top_p', default=1.0, type=float, help='Cumulative probability of the top tokens to consider.')
    parser.add_argument('--top_k', default=-1, type=int, help='the number of top tokens to consider.')
    parser.add_argument('--seed', default=None, type=int, help='seed size')
    parser.add_argument('--max_tokens', default=16, type=int, help='Maximum number of output tokens.')
    parser.add_argument('--min_tokens', default=0, type=int, help='Minmun number of output tokens.')
    parser.add_argument('--logprobs', default=None, type=int, help='Number of log probabilities to return per output token.')
    parser.add_argument("--enforce_eager", action="store_true", help="enable eager.")
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9, help='Fraction of GPU memory to be used for the model execution.')
    ## Others
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size for the map function.")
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
