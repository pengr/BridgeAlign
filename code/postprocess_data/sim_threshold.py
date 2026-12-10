import os
import random
import numpy as np
import argparse
import json
from tqdm import tqdm
from functools import partial
from collections import defaultdict
from datasets import load_dataset, load_from_disk, concatenate_datasets
import torch

def fix_seed(seed=42):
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

def analyze_dataset_statistics(dataset, text_threshold=0.9, instruction_threshold=0.8, prefix="", num_proc=4):
    # 初始化统计信息容器
    text_stats = defaultdict(lambda: defaultdict(list))
    distance_stats = defaultdict(lambda: defaultdict(list))
    
    # 直接迭代数据集
    print(f"\n{prefix}Collecting statistics...")
    for example in tqdm(dataset):
        domain_type = example.get('domain_type', 'unknown')
        
        # 收集文本距离统计
        target_fields = ["seed_text_distance", "round1_text_distance", "round2_text_distance", "round3_text_distance"]
        for field in target_fields:
            text_stats[field][domain_type].append(example[field])
        
        # 收集指令距离统计
        distances = np.array(example["insturctions_distance"])
        for src, tar in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            distance_stats[f"distance_{src}_{tar}"][domain_type].append(distances[src][tar])

    
    # 打印统计信息
    print(f"\n{prefix}Dataset Statistics:")
    print(f"Dataset size: {len(dataset)}")

    domain_thresholds = {}
    
    # 分析文本距离统计部分
    for field in target_fields:
        print(f"\n{'#'*50}\nCompute {field}\n{'#'*50}")
        for domain_type, values in text_stats[field].items():
            stats = {
                    'count': len(values),
                    '95p': np.percentile(values, 95),
                    '5p': np.percentile(values, 5),  # 新增
                    'max': np.max(values),
                    'min': np.min(values),  # 新增
                    'count_threshold': np.sum(np.array(values) > text_threshold),
                    'ratio_threshold': np.sum(np.array(values) > text_threshold) / len(values)
                    }
            print(f"{prefix}Domain {domain_type}: \t number is {stats['count']}, \t "
                f"95p is {stats['95p']:.2f}, \t 5p is {stats['5p']:.2f}, \t "  # 修改打印信息
                f"max is {stats['max']:.2f}, \t min is {stats['min']:.2f}, \t "  # 修改打印信息
                f"distance>{text_threshold} number is {stats['count_threshold']} and ratio is {stats['ratio_threshold']:.2f}")
            
            if field == "seed_text_distance":
                domain_thresholds[domain_type] = max(stats['95p'], text_threshold)

    # 分析指令距离统计部分
    for src, tar in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        print(f"\nCompute {src}_{tar} distance")
        for domain_type, values in distance_stats[f"distance_{src}_{tar}"].items():
            stats = {
                'count': len(values),
                '95p': np.percentile(values, 95),
                '5p': np.percentile(values, 5),  # 新增
                'max': np.max(values),
                'min': np.min(values),  # 新增
                'count_threshold': np.sum(np.array(values) > instruction_threshold),
                'ratio_threshold': np.sum(np.array(values) > instruction_threshold) / len(values)
            }
            print(f"{prefix}Domain {domain_type}: \t number is {stats['count']}, \t "
                f"95p is {stats['95p']:.2f}, \t 5p is {stats['5p']:.2f}, \t "  # 修改打印信息
                f"max is {stats['max']:.2f}, \t min is {stats['min']:.2f}, \t "  # 修改打印信息
                f"distance>{instruction_threshold} number is {stats['count_threshold']} and ratio is {stats['ratio_threshold']:.2f}")

    return domain_thresholds

def filter_dataset(dataset, domain_thresholds, text_threshold=0.9, instruction_threshold=0.8, num_proc=4):
    return dataset.filter(
        lambda x: (x['seed_text_distance'] <= domain_thresholds[x['domain_type']] and
                  not any(d > instruction_threshold or d < 0.2 for row in x["insturctions_distance"] for d in row)),
        num_proc=num_proc,
        desc="Filtering dataset",
    )

def main(args):
    fix_seed(args.seed)

    print(f"Loading '{args.input_path}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input_path, split="train", num_proc=16)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path) for path in tqdm(args.input_path)
        ])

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
            sampled_indices.extend(random.sample(segment_indices, 
                                 min(1000 // num_segments, len(segment_indices))))
        dataset = dataset.select(sampled_indices)

    # 分析和过滤数据集
    domain_thresholds = analyze_dataset_statistics(dataset, args.text_threshold, args.instruction_threshold, "Original ", args.num_proc)
    filtered_dataset = filter_dataset(dataset, domain_thresholds, args.text_threshold, args.instruction_threshold, args.num_proc)
    analyze_dataset_statistics(filtered_dataset, args.text_threshold, args.instruction_threshold, "Filtered ", args.num_proc)

    # 保存结果
    print(f"Saving to '{args.output_path}'...")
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Similarity Calculation and Filtering Manager")
    parser.add_argument("--input_path", type=str, nargs="+", help="input data path")
    parser.add_argument("--output_path", type=str, help='output data path')
    parser.add_argument("--json", action="store_true", help="Input is json dataset")
    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove")
    parser.add_argument("--text_threshold", type=float, default=0.9, help="Text Similarity threshold in the dataset")
    parser.add_argument("--instruction_threshold", type=float, default=0.8, help="Instruction Similarity threshold in the dataset")
    parser.add_argument('--seed', default=42, type=int, help='seed size')
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--shard1", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--debug_prompt", action="store_true", help="Debugging prompt options")
    parser.add_argument("--save_format", type=str, choices=['arrow', 'json'], default='arrow', help="Format to save the dataset")
    parser.add_argument("--save_workers", default=1, type=int, help="number of huggingface save processes")
    parser.add_argument("--ignore_columns", type=str, nargs="+", default=None, help="Columns to ignore when saving to JSON")
    parser.add_argument("--num_proc", type=int, default=4, help="Number of processes for dataset operations")
    args = parser.parse_args()
    main(args)