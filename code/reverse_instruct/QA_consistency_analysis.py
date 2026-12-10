import os
import re
import argparse
from datasets import load_from_disk, load_dataset
import json
import time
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

def analyze_scores(dataset, args):
    print("\nFiltering datasets...")
    start_time = time.time()
    
    high_score_dataset = dataset.filter(
        lambda x: filter_scores(x, args),
        num_proc=args.num_workers,
        desc="Filtering high score samples"
    )
    
    low_score_dataset = dataset.filter(
        lambda x: not filter_scores(x, args),
        num_proc=args.num_workers,
        desc="Filtering low score samples"
    )

    print(f"\n=== Score Distribution ===")
    print(f"Number of qualified samples: {len(high_score_dataset)}")
    print(f"Number of unqualified samples: {len(low_score_dataset)}")
    print(f"Filtering completed in {time.time() - start_time:.2f}s")

    high_score_path = os.path.join(args.output_path[0], "high_score_samples")
    os.makedirs(high_score_path, exist_ok=True)
    print(f"\nSaving high score samples to {high_score_path}")
    high_score_dataset.save_to_disk(
        high_score_path, 
        num_proc=args.save_workers
    )

    low_score_path = os.path.join(args.output_path[0], "low_score_samples")
    os.makedirs(low_score_path, exist_ok=True)
    print(f"\nSaving low score samples to {low_score_path}")
    low_score_dataset.save_to_disk(
        low_score_path, 
        num_proc=args.save_workers
    )

    print("\nDatasets saved in arrow format successfully!")

def main(args):
    fix_seed(args.seed)

    print(f"Loading '{args.input_path}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input_path, split="train", num_proc=args.num_workers)
    else:
        dataset = load_from_disk(args.input_path[0])
    print(f"Loaded '{args.input_path}'")
    print(f"Dataset size: {len(dataset)}")

    if args.shard[0] > 1:
        dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)
        print(f"Using shard {args.shard[1]} of {args.shard[0]}, size: {len(dataset)}")

    print("\nAnalyzing score distributions...")
    analyze_scores(dataset, args)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze score distributions in dataset")
    parser.add_argument("--input_path", type=str, nargs="+", help="input data path.")    
    parser.add_argument("--output_path", type=str, nargs="+", help="output data path.")
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    parser.add_argument('--seed', default=42, type=int, help='seed for random number generation')
    parser.add_argument('--score_key', type=str, help='the key of score result')
    parser.add_argument('--save_workers', default=8, type=int, help='number of workers for saving')
    parser.add_argument('--num_workers', default=4, type=int, help='number of workers for processing')
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    
    args = parser.parse_args()
    main(args)
