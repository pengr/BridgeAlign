import os
import gc
import time
import random
import argparse
from tqdm import tqdm
import numpy as np
import torch
from datasets import load_from_disk, load_dataset, concatenate_datasets
import json
import random
import numpy as np
import torch
import re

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

def load_prompt(prompt_path):
    with open(prompt_path, 'r') as file:
        return file.read()


def clean_json_string(json_str):
    json_str = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', json_str)
    return json_str

def extract_answer(input_text, args):
    if args.input_field == 'text':
        return input_text
    start_index = input_text.find('{')
    end_index = input_text.rfind('}')
    if start_index != -1 and end_index != -1 and start_index < end_index:
        json_str = clean_json_string(input_text[start_index:end_index + 1])
    elif start_index != -1 and end_index==-1:
        json_str = clean_json_string(input_text[start_index:]+'"}')
    else:
        return input_text
    try:
        return json.loads(json_str)['refined_text']
    except:
        try:
            return re_text_josn(json_str)
        except:
            print(json_str)
            return json_str

def re_text_josn(input_text):
    prex = "\"refined_text\": \""
    if input_text.find(prex) != -1:
        pre = input_text.split(prex)[1]
        post = pre.split("\"}")[0]
        return post
    else:            
        print(input_text)
        return input_text

def filter_scores(example, args):
    """过滤单个样本的函数"""
    try:
        score_text = example[args.score_key]
        match = re.search(r'\{[\s\S]*\}', score_text)
        if not match:
            return False
        
        json_part = match.group(0)
        data = json.loads(json_part)
        score = data.get("score")
        
        return str(score) == "1"
    except Exception as e:
        return False

def main(args):
    fix_seed(args.seed)

    print(f"Loading '{args.input_path}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input_path, split="train", num_proc=16)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path) for path in tqdm(args.input_path)
        ])
    print(f"Loaded '{args.input_path}'")
    print(f"Dataset size: {len(dataset)}")

    if args.remove_column_names:
        dataset = dataset.remove_columns(args.remove_column_names)

    start_time = time.time()
    dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)

    filtered_dataset = dataset.filter(
        lambda x: filter_scores(x, args),
        num_proc=args.num_workers,
        desc="Filtering high quality samples"
    )

    print(f"Kept {len(filtered_dataset)} examples after filtering")
    args.output_path = args.output_path[0]
    if args.save_format == 'arrow':
        os.makedirs(args.output_path, exist_ok=True)
        filtered_dataset.save_to_disk(args.output_path, num_proc=args.save_workers)
        print(f"Saved to '{args.output_path}' in arrow format")
    elif args.save_format == 'json':
        json_path = args.output_path + '.json' if not args.output_path.endswith('.json') else args.output_path
        save_to_json(filtered_dataset, json_path, args.ignore_columns)
        print(f"Saved to '{json_path}' in JSON format")
    else:
        raise ValueError(f"Unsupported save format: {args.save_format}")

    print(f"Finished quality filtering in {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze score distributions in dataset")
    parser.add_argument("--input_path", type=str, nargs="+", help="input data path.")    
    parser.add_argument("--output_path", type=str, nargs="+", help="output data path.")
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove.")
    parser.add_argument('--seed', default=42, type=int, help='seed for random number generation')
    parser.add_argument("--save_format", type=str, choices=['arrow', 'json'], default='arrow', help="Format to save the dataset (arrow or json)" )
    parser.add_argument('--score_key', type=str, help='the key of score result')
    parser.add_argument('--save_workers', default=8, type=int, help='number of workers for saving')
    parser.add_argument('--num_workers', default=4, type=int, help='number of workers for processing')
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    
    args = parser.parse_args()
    main(args)
