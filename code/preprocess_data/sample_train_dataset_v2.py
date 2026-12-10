import argparse
from datasets import load_from_disk, load_dataset, concatenate_datasets, Dataset
import numpy as np
from collections import Counter
import os
from tqdm import tqdm
import json

def sample_by_domain_ratio(dataset, domain_ratios):
    """
    根据指定的domain比例采样数据
    domain_ratios: 字典，key为domain名称，value为该domain需要采样的比例（1表示全部保留，小于1表示采样该比例）
    """
    # 存储最终采样的索引
    final_indices = []
    
    # 为每个指定的domain进行采样
    for domain, ratio in domain_ratios.items():
        # 获取该domain的所有索引
        domain_indices = np.where(np.array(dataset[args.input_field]) == domain)[0]
        
        if ratio >= 1:
            # 如果比例大于等于1，保留所有数据
            sampled_indices = domain_indices
        else:
            # 如果比例小于1，随机采样指定比例的数据
            samples_needed = int(len(domain_indices) * ratio)
            np.random.seed(42)
            sampled_indices = np.random.choice(domain_indices, size=samples_needed, replace=False)
        
        final_indices.extend(sampled_indices)
        print(f'Domain {domain}: sampled {len(sampled_indices)} out of {len(domain_indices)} samples ({ratio:.2f})')
    
    # 对索引排序
    final_indices = sorted(final_indices)
    sampled_dataset = dataset.select(final_indices)
    return sampled_dataset, final_indices

def get_domain_distribution(dataset):
    """计算数据集中各个domain的分布"""
    domain_counts = Counter(dataset[args.input_field])
    total = sum(domain_counts.values())
    return {domain: count/total for domain, count in domain_counts.items()}

def parse_ratio_string(ratio_str):
    """解析比例字符串为字典"""
    if not ratio_str:
        return None
    
    try:
        # 将字符串分割成键值对
        pairs = [pair.strip() for pair in ratio_str.split(',')]
        ratios = {}
        for pair in pairs:
            domain, ratio = pair.split(':')
            ratios[domain.strip()] = float(ratio.strip())
        return ratios
    except Exception as e:
        raise ValueError(f"Invalid ratio format. Expected format: 'domain1:ratio1,domain2:ratio2'. Error: {e}")

def main(args):
    print(f"Loading '{args.input}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input, split="train", num_proc=16)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path)
            for path in tqdm(args.input)
        ])
    print(f"Loaded '{args.input}'")

    dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)
    print(f"Original dataset size: {len(dataset)}")
    
    # 获取原始domain分布
    original_distribution = get_domain_distribution(dataset)
    print(f"Original domain distribution: {original_distribution}")
    
    # 处理自定义比例
    if args.custom_ratios:
        domain_ratios = parse_ratio_string(args.custom_ratios)
        print(f"Custom ratios provided: {domain_ratios}")
        
        # 验证所有指定的domain是否存在于数据集中
        for domain in domain_ratios:
            if domain not in original_distribution:
                raise ValueError(f"Domain '{domain}' specified in custom ratios does not exist in dataset")
        
        # 对于未指定的domain，检查是否存在于数据集中
        for domain in original_distribution:
            if domain not in domain_ratios:
                print(f"Warning: Domain '{domain}' exists in dataset but no ratio specified, it will be ignored")
    else:
        # 如果没有提供自定义比例，使用原始分布
        domain_ratios = {domain: 1.0 for domain in original_distribution}
    
    # 按照指定比例采样数据
    sampled_dataset, final_indices = sample_by_domain_ratio(
        dataset,
        domain_ratios=domain_ratios
    )
    
    print(f"Sampled dataset size: {len(sampled_dataset)}")
    
    # 保存采样后的数据集
    if not os.path.exists(os.path.dirname(args.output)):
        os.makedirs(os.path.dirname(args.output))
    
    sampled_dataset.to_json(args.output)
    print(f"Saved sampled dataset to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for selecting percentile from a dataset.")
    parser.add_argument("--input", type=str, nargs="+", help="Path to the input file.")
    parser.add_argument("--output", type=str, help="Path to save the output file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset.")
    parser.add_argument("--input_field", type=str, default="source", help="Field in the dataset to sample.")
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    parser.add_argument("--custom_ratios", type=str, help="Custom domain ratios in format 'domain1:ratio1,domain2:ratio2'")
    args = parser.parse_args()
    main(args)