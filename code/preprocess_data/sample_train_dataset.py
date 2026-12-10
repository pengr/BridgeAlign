import argparse
from datasets import load_from_disk, load_dataset, concatenate_datasets, Dataset
import numpy as np
from collections import Counter
import os
import pickle


def custom_sort_key(item):
    # 提取 chunk 和 half 的数字部分
    parts = item.split('_')
    chunk_num = int(parts[1].replace('chunk', ''))
    half_num = int(parts[2].replace('half', ''))
    
    return (chunk_num, half_num)

def sample_by_domain_ratio(dataset, total_samples, domain_ratios):
    # 存储每个域的索引
    domain_indices = {}
    
    # 获取每个域的索引
    for domain in domain_ratios.keys():
        domain_indices[domain] = np.where(np.array(dataset['source_domain']) == domain)[0]
    
    # 计算每个域的采样数
    domain_samples = {}
    for domain, ratio in domain_ratios.items():
        domain_samples[domain] = round(total_samples * ratio)
    
    # 调整以确保总数精确
    current_total = sum(domain_samples.values())
    if current_total != total_samples:
        # 找出需要调整的域
        diff = total_samples - current_total
        adjustment_domain = max(domain_ratios.keys(), key=lambda d: domain_samples[d])
        domain_samples[adjustment_domain] += diff
    
    # 存储最终采样的索引
    final_indices = []
    
    # 为每个域采样
    for domain, samples_for_domain in domain_samples.items():
        indices = domain_indices[domain]
        np.random.seed(42)  # 设置随机种子
        sampled_indices = np.random.choice(
            indices, 
            size=min(samples_for_domain, len(indices)), 
            replace=False
        )
        final_indices.extend(sampled_indices)
        
        print(f'Domain {domain}: sampled {len(sampled_indices)} samples')
    
    final_indices = sorted(final_indices)
    # 从原始数据集中抽取子集
    sampled_dataset = dataset.select(final_indices)
    return sampled_dataset, final_indices

def load_attributes_for_dataset(args, path, seed=42):
    """加载单个数据集的属性"""
    try:
        print(f"Loading {path}")
        dataset = load_from_disk(path)
        # 获取domain信息
        domain_map = dict(Counter(dataset['source_domain']))
        num = len(dataset)
        return domain_map, num, dataset # 返回metrics、序列token长度和领域
    except Exception as e:
        print("*****"* 10)
        print(f"PROBLEM WITH LOADING ATTRIBUTES FOR PATH '{path}'")
        print("*****" * 10)
        raise e

def main(args):
    path_list = [name for name in os.listdir(args.inputs) if name.startswith('train')]
    path_list = sorted(path_list, key=custom_sort_key)
    # print(path_list)
    total_samples_num = args.sample_num
    for path in path_list:
        print(f'\n****** process {os.path.join(args.inputs, path)} ******\n')
        cur_sample_num = min(args.sample_per_shard_num, total_samples_num)
        domain_map, total_dataset_num, dataset = load_attributes_for_dataset(args, os.path.join(args.inputs, path))
        
        print(f"origin dataset domain map: {domain_map}")
        print(f"origin dataset size: {total_dataset_num}\n")
        domain_map_ratio = {}
        for key, value in domain_map.items():
            domain_map_ratio[key] = value / total_dataset_num
        
        sampled_dataset, final_indices = sample_by_domain_ratio(dataset, 
                                          total_samples=cur_sample_num, 
                                          domain_ratios=domain_map_ratio)
        
        print(f"sampled dataset len: {len(sampled_dataset)}\n")
        if not os.path.exists(args.output + f"/{path}/state.json"):
            # with open(os.path.join('xx/hongyu/sample_indices', path + '.pkl'), 'wb') as f:
            #     pickle.dump(final_indices, f)
            sampled_dataset.save_to_disk(args.output + f"/{path}", num_proc=args.num_workers)
            print(f"save to {args.output + path}")
        total_samples_num -= args.sample_per_shard_num
        if total_samples_num <= 0:
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for selecting percentile from a dataset.")
    parser.add_argument("--inputs", default='/path/to/data/DataSyn/Slimpajama-627B/preprocessed/', type=str, nargs="+", help="Path to the input datasets.")
    parser.add_argument("--output", default = '/path/to/data/DataSyn/Slimpajama-627B/preprocessed_250k', type=str, help="Path to the output dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for random selection. NOTE: seed will also depend on folder name of dataset.")
    parser.add_argument("--sample_num", type=int, default=250000, help="Total number of samples to extract from the dataset")
    parser.add_argument("--sample_per_shard_num", type=int, default=2100, help="Number of samples per data shard for distributed processing")
    parser.add_argument("--num_workers", type=int, default=32, help="Workers for saving.")
    args = parser.parse_args() 
    print("Arguments:", args)
    main(args)