import os
import gc
import time
import random
import argparse
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import torch
from multiprocessing import Manager
from datasets import load_from_disk, load_dataset, concatenate_datasets
import json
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
    'applicability': {'min_score': 4, 'scores': [
        'Tone and Expression',
        'Genre Focus',
        'Vocabulary Richness',
        'Knowledge Depth and Breadth'
    ]},
    'advancement': {'min_score': 3, 'scores': [
        'Literary Diversity',
        'Theme Exploration Depth',
        'Humanities Creativity',
        'Emotional Expression'
    ]},
}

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
        
def passes_quality_filters(example, args):
    if not example.get(args.score_field, 0) >= args.min_score:
        return False

    quality_data = example.get(args.input_field, {})
    if not quality_data:
        return False

    for category in SCORE_REQUIREMENTS.values():
        for score_name in category['scores']:
            score = quality_data.get(score_name, {}).get('score')
            if not isinstance(score, (int, float)) or score < category['min_score']:
                return False
    return True

def process_domain(dataset, domain_type, args):
    domain_dataset = dataset.filter(
        lambda x: x.get('domain_type') == domain_type,
        num_proc=args.num_workers,
    ).sort(args.score_field, reverse=True)
    
    if len(domain_dataset) == 0:
        return

    print(f"Saving to '{args.output}'...")
    if args.save_format == 'arrow':
        save_path = os.path.join(args.output, domain_type)
        os.makedirs(save_path, exist_ok=True)
        domain_dataset.save_to_disk(save_path, num_proc=args.save_workers)
        print(f"Saved domain {domain_type} to '{save_path}' in arrow format")
    elif args.save_format == 'json':
        save_path = os.path.join(args.output, f"{domain_type}.json")
        save_to_json(domain_dataset, save_path, args.ignore_columns)
        print(f"Saved domain {domain_type} to '{save_path}' in JSON format")
    else:
        raise ValueError(f"Unsupported save format: {args.save_format}")

    print(f"\nDomain: {domain_type} | Documents: {len(domain_dataset)}")
    print(f"Score range: {domain_dataset[-1][args.score_field]:.2f} - {domain_dataset[0][args.score_field]:.2f}")
    
    # 打印前3个最高分文档作为示例
    for i, example in enumerate(domain_dataset.select(range(min(args.case_size, len(domain_dataset))))):
        print(f"\nRank {i+1}, Score: {example[args.score_field]}")
        for field in ['round_text']:
            if field in example:
                print(f"{field}: {example[field]}")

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

    # 移除指定列
    if args.remove_column_names:
        dataset = dataset.remove_columns(args.remove_column_names)

    start_time = time.time()
    dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)

    filtered_dataset = dataset.filter(
        lambda x: passes_quality_filters(x, args),
        num_proc=args.num_workers
    )
    print(f"Kept {len(filtered_dataset)} examples after filtering")
    if args.save_format == 'arrow':          # 使用原有的 arrow 格式保存
        os.makedirs(args.output, exist_ok=True)
        filtered_dataset.save_to_disk(args.output, num_proc=args.save_workers)
        print(f"Saved to '{args.output}' in arrow format")
    elif args.save_format == 'json':         # 保存为 JSON 格式
        json_path = args.output + '.json' if not args.output.endswith('.json') else args.output
        save_to_json(filtered_dataset, json_path, args.ignore_columns)
        print(f"Saved to '{json_path}' in JSON format")
    else:
        raise ValueError(f"Unsupported save format: {args.save_format}")

    # domains = set(filtered_dataset['domain_type'])
    # for domain in tqdm(domains):
    #     process_domain(filtered_dataset, domain, args)
    print(f"Finished quality filtering in {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for processing and saving domain-specific datasets.")
    parser.add_argument("--input", type=str, nargs="+", required=True, help="Path to the input dataset(s)")
    parser.add_argument("--output", type=str, required=True, help="Path to save the output datasets")
    parser.add_argument("--lang", default='en', choices=['en', 'zh'], help='Language name')
    parser.add_argument("--score_field", type=str, default="weighted_score", help="Score Field in the dataset.")
    parser.add_argument("--input_field", type=str, default="quality_annotate", help="Input Field in the dataset.")
    # parser.add_argument("--filter_field", type=str, default="quality_filter", help="Filtered Field in the dataset.")
    # parser.add_argument("--output_field", type=str, default="domain_type", help="Output Field in the dataset.")
    parser.add_argument("--min_score", type=float, default=55.0, help="Minimum weighted score threshold")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of workers for parallel processing")
    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove.")
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset.")
    parser.add_argument("--case_size", type=int, default=3, help="Number of sample documents to print")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--json", action="store_true", help="Input is JSON dataset.")
    parser.add_argument('--save_workers', default=1, type=int, help='number of huggingface save processes')
    parser.add_argument("--save_format", type=str, choices=['arrow', 'json'], default='arrow', help="Format to save the dataset (arrow or json)" )
    parser.add_argument("--ignore_columns", type=str, nargs="+", default=None, help="Columns to ignore when saving to JSON" )
    args = parser.parse_args()
    main(args)