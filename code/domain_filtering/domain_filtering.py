import os
import re
import time
import json
import random
import argparse
from tqdm import tqdm
from multiprocessing import Manager, Lock
from datasets import load_from_disk, load_dataset, concatenate_datasets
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

# 合并领域映射，并标识是否为异常领域
DOMAIN_MAPPING = [
    ('[A]哲学', '[A]Philosophy', '哲学', 'Philosophy', '[A]', 'A'),
    ('[B]经济', '[B]Economics', '经济', 'Economics', '[B]', 'B'),
    ('[C]法律', '[C]Law', '法律', 'Law', '[C]', 'C'),
    ('[D]政治', '[D]Politics', '政治', 'Politics', '[D]', 'D'),
    ('[E]社会学', '[E]Sociology', '社会学', 'Sociology', '[E]', 'E'),
    ('[F]健康与护理', '[F]Health and Nursing', '健康与护理', 'Health and Nursing', '[F]', 'F'),
    ('[G]地理', '[G]Geography', '地理',  'Geography', '[G]', 'G'),
    ('[H]教育', '[H]Education', '教育', 'Education', '[H]', 'H'),
    ('[I]体育', '[I]Sports', '体育', 'Sports', '[I]', 'I'),
    ('[J]文学', '[J]Literature', '文学', 'Literature', '[J]', 'J'),
    ('[K]历史', '[K]History', '历史', 'History', '[K]', 'K'),
    ('[L]管理', '[L]Management', '管理', 'Management', '[L]', 'L'),
    ('[M]艺术', '[M]Arts', '艺术', 'Arts', '[M]', 'M'),
    ('[N]心理学', '[N]Psychology', '心理学', 'Psychology', '[N]', 'N'),
    ('[O]杂项', '[O]Miscellaneous', '杂项', 'Miscellaneous', '[O]', 'O'),
]
ENGLISH_DOMAINS = [
    'Philosophy', 'Economics', 'Law', 'Politics',
    'Sociology', 'Health and Nursing', 'Geography', 'Education', 
    'Sports', 'Literature', 'History', 'Management', 
    'Arts', 'Psychology'
]
def standardize_domain(domain_str, lang):
    pattern = r'^\[?([A-Z])?\]?[-\s]?(.+)$' # 正则匹配 [X]名称 或 X 或 名称
    match = re.match(pattern, domain_str)
    if match:  # 在 DOMAIN_MAPPING 中找到 name 出现的第一个值，始终以"[X]名称"的格式返回；如果找不到，返回 None
        _, name = match.groups()
        for v in DOMAIN_MAPPING:
            if name in v:
                return v[0] if lang == 'zh' else v[1]
    return None

def clean_json_string(json_str):
    # 移除或替换控制字符
    json_str = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', json_str)
    return json_str

def extract_answer(input_text):
    start_index = input_text.find('{')
    end_index = input_text.rfind('}')
    if start_index != -1 and end_index != -1 and start_index < end_index:
        json_str = clean_json_string(input_text[start_index:end_index + 1])
    elif end_index==-1:
        json_str = clean_json_string(input_text[start_index:]+'"}')
    else:
        raise ValueError
    try:
        json.loads(json_str)
    except:
        # print(json_str)
        # print("input_text")
        # print(input_text)
        pass
    return json.loads(json_str)

def domain_filtering(args, dataset):
    criteria = ('Domain Types', 'Confidence') if args.lang == "en" else ('领域类型', '置信度')

    with Manager() as manager:
        error_counter = manager.Value('i', 0)

        def domain_annotate(example):
            try:
                llm_response_str = example.get(args.input_field).strip()
                # llm_response = json.loads(re.sub(r'\n\s*', '', llm_response_str)) ## 需要更换下述extract_answer的方式提取领域类型
                llm_response = extract_answer(llm_response_str)

                # 合并置信度判断逻辑
                confidence = llm_response[criteria[1]]
                if (isinstance(confidence, (int, float)) and confidence < 5) or \
                   (isinstance(confidence, str) and float(confidence.strip()) < 5):
                    return {args.filter_field: True, args.output_field: None}

                domain_type = llm_response[criteria[0]].strip()
                # 领域是“None”
                if domain_type == "None":
                    return {args.filter_field: True, args.output_field: None}

                # 直接返回保留标记和领域类型
                return {args.filter_field: False, args.output_field: domain_type}

            except Exception as e:
                error_counter.value += 1
                return {args.filter_field: True, args.output_field: None}

        # 单次映射操作完成标记
        dataset = dataset.map(
            domain_annotate,
            remove_columns=args.remove_column_names,
            num_proc=args.num_workers,
            desc="Annotating examples to delete",
        )

        # 单次过滤操作
        dataset = dataset.filter(
            lambda x: not x[args.filter_field],
            num_proc=args.num_workers,
            desc="Filtering examples",
        )
        print(f"Errors: {error_counter.value}, Kept counter: {len(dataset)}")
        dataset = dataset.filter(
            lambda x: x[args.output_field] in ENGLISH_DOMAINS,
            num_proc=args.num_workers,
            desc="Filtering examples",
        )
        print(f"Filter domain, Kept counter: {len(dataset)}")

    return dataset


def main(args):
    fix_seed(args.seed)

    print(f"Loading '{args.input}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input, split="train", num_proc=16)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path) for path in tqdm(args.input)
        ])
    print(f"Loaded '{args.input}'")

    start_time = time.time()
    dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)
    dataset = domain_filtering(args, dataset)
    print(f"Finished domain filtering in {time.time() - start_time:.2f}s")

    print(f"Saving to '{args.output}'...")
    os.makedirs(args.output, exist_ok=True)
    dataset.save_to_disk(args.output, num_proc=args.num_workers)
    print(f"Saved to '{args.output}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for domain filtering a dataset.")
    parser.add_argument("--input", type=str, nargs="+", help="Path to the input datasets.")
    parser.add_argument("--output", type=str, help="Path to the output dataset.")
    parser.add_argument("--lang", default='en', choices=['en', 'zh'], help='Language name')
    parser.add_argument("--input_field", type=str, default="llm_response", help="Input Field in the dataset.")
    parser.add_argument("--filter_field", type=str, default="domain_filter", help="Filtered Field in the dataset.")
    parser.add_argument("--output_field", type=str, default="domain_type", help="Output Field in the dataset.")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers.")
    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove.")
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--json", action="store_true", help="Input is JSON dataset.")
    args = parser.parse_args()
    main(args)