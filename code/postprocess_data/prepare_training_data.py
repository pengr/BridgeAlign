import os
import re
import time
import json
import random
import argparse
from collections import defaultdict
from itertools import islice
from multiprocessing import Manager
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm
from datasets import load_from_disk, load_dataset, concatenate_datasets
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split

def fix_seed(seed=42):
    """固定随机种子"""
    assert isinstance(seed, int)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def save_to_jsonl(data, output_path):
    """保存数据到jsonl文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def keep_columns(dataset, keep_column_names):
    """只保留数据集中指定的列"""
    if keep_column_names:
        if isinstance(dataset, dict):
            return {k: v.select_columns(keep_column_names) for k, v in dataset.items()}
        else:
            return dataset.select_columns(keep_column_names) # 强制数据保留在内存中, # 确保不生成缓存文件
    return dataset


def format_chat_template(example, data_type, system_prompt) -> Dict:
    """创建模型对话格式"""
    rewards = [
            [example["weighted_score"], example["seed_reverse_weighted_score"]],
            [example["round1_weighted_score"], example["round1_reverse_weighted_score"]],
            [example["round2_weighted_score"], example["round2_reverse_weighted_score"]],
            [example["round3_weighted_score"], example["round3_reverse_weighted_score"]]
        ]
    response_mapping = [
            [example["text"], example["reverse_text_seed"]],
            [example["round1_text"], example["round1_reverse_text"]],
            [example["round2_text"], example["round2_reverse_text"]],
            [example["round3_text"], example["round3_reverse_text"]]
    ]
    # 排序为升序
    rank_rewards_id = np.array(rewards, dtype=float).argsort().tolist()

    score_chosen_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["round3_reverse_instruction"]},
        {"role": "assistant", "content": response_mapping[3][rank_rewards_id[3][1]]},
        {"role": "user", "content": example["round2_reverse_instruction"]},
        {"role": "assistant", "content": response_mapping[2][rank_rewards_id[2][1]]},
        {"role": "user", "content": example["round1_reverse_instruction"]},
        {"role": "assistant", "content": response_mapping[1][rank_rewards_id[1][1]]},
        {"role": "user", "content": example["reverse_instruction_seed"]},
        {"role": "assistant", "content": response_mapping[0][rank_rewards_id[0][1]]}
    ]
    
    score_rejected_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["round3_reverse_instruction"]},
        {"role": "assistant", "content": response_mapping[3][rank_rewards_id[3][0]]},
        {"role": "user", "content": example["round2_reverse_instruction"]},
        {"role": "assistant", "content": response_mapping[2][rank_rewards_id[2][0]]},
        {"role": "user", "content": example["round1_reverse_instruction"]},
        {"role": "assistant", "content": response_mapping[1][rank_rewards_id[1][0]]},
        {"role": "user", "content": example["reverse_instruction_seed"]},
        {"role": "assistant", "content": response_mapping[0][rank_rewards_id[0][0]]}
    ]

    base_chosen_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example["round3_reverse_instruction"]},
        {"role": "assistant", "content": example["round3_text"]},
        {"role": "user", "content": example["round2_reverse_instruction"]},
        {"role": "assistant", "content": example["round2_text"]},
        {"role": "user", "content": example["round1_reverse_instruction"]},
        {"role": "assistant", "content": example["round1_text"]},
        {"role": "user", "content": example["reverse_instruction_seed"]},
        {"role": "assistant", "content": example["text"]}
    ]
    
    # 创建新的example字典，移除已在messages中使用的字段
    unused_fields = {
        "round3_reverse_instruction", "round3_text", "round3_reverse_text",
        "round2_reverse_instruction", "round2_text", "round2_reverse_text",
        "round1_reverse_instruction", "round1_text", "round1_reverse_text",
        "reverse_instruction_seed", "text", "reverse_text_seed"
    }
    
    # 获取所有未使用字段的值
    metadata = {k: v for k, v in example.items() if k not in unused_fields}

    if data_type == 'sft_best_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruction_seed"]},
                {"role": "assistant", "content": example["text"]}
            ],
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'sft_best_machine_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruction_seed_new"]},
                {"role": "assistant", "content": example["reverse_text_seed"]}
            ],
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'sft_good_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["round1_reverse_instruction"]},
                {"role": "assistant", "content": example["round1_text"]}
            ],
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'sft_fair_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["round2_reverse_instruction"]},
                {"role": "assistant", "content": example["round2_text"]}
            ],
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'sft_vanilla_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["round3_reverse_instruction"]},
                {"role": "assistant", "content": example["round3_text"]}
            ],
            **metadata  # 添加所有元数据字段
        }
        return messages 
    elif data_type == 'sft_good_machine_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["round1_reverse_instruction"]},
                {"role": "assistant", "content": example["round1_reverse_text"]}
            ],
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'sft_complete_multi_turn':
        messages = {
            "messages": base_chosen_messages,
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'sft_implicit_multi_turn':
        # 随机选择1-2个轮次删除
        turns_to_remove = random.sample([(1,2), (3,4), (5,6)], random.randint(1,2))
        indices_to_remove = [i for turn in turns_to_remove for i in turn]
        messages = {
            "messages": [msg for i, msg in enumerate(base_chosen_messages) if i not in indices_to_remove],
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'alignment_single_turn':
        messages = {
            "chosen_messages_1": [score_chosen_messages[0]] + [score_chosen_messages[1]] + [score_chosen_messages[2]],
            "rejected_messages_1": [score_rejected_messages[0]] + [score_rejected_messages[1]] + [score_rejected_messages[2]],
            "chosen_messages_2": [score_chosen_messages[0]] + [score_chosen_messages[3]] + [score_chosen_messages[4]],
            "rejected_messages_2": [score_rejected_messages[0]] + [score_rejected_messages[3]] + [score_rejected_messages[4]],
            "chosen_messages_3": [score_chosen_messages[0]] + [score_chosen_messages[5]] + [score_chosen_messages[6]],
            "rejected_messages_3": [score_rejected_messages[0]] + [score_rejected_messages[5]] + [score_rejected_messages[6]],
            "chosen_messages_4": [score_chosen_messages[0]] + [score_chosen_messages[7]] + [score_chosen_messages[8]],
            "rejected_messages_4": [score_rejected_messages[0]] + [score_rejected_messages[7]] + [score_rejected_messages[8]],
            **metadata  # 添加所有元数据字段
        }
        return messages
        # 由下游DPO提取四个preference data
    elif data_type == 'alignment_multi_turn':
        messages = {
            "chosen_messages": score_chosen_messages,
            "rejected_messages": score_rejected_messages,
            **metadata  # 添加所有元数据字段
        }
        return messages
    elif data_type == 'alignment_pldpo':
        rewards = [
            example["seed_reverse_weighted_score"],
            example["round1_weighted_score"],
            example["round1_reverse_weighted_score"],
            example["round2_reverse_weighted_score"]
        ]
        rank_rewards_id = np.array(rewards, dtype=float).argsort()[::-1].tolist()
        response_mapping = {
            0: {"role": "assistant", "content": example["reverse_text_seed"]},
            1: {"role": "assistant", "content": example["round1_text"]},
            2: {"role": "assistant", "content": example["round1_reverse_text"]},
            3: {"role": "assistant", "content": example["round2_reverse_text"]},
        }
        messages = {
            "messages": [base_chosen_messages[0], base_chosen_messages[7]] + [response_mapping[idx] for idx in rank_rewards_id],
            **metadata  # 添加所有元数据字段
        }
        return messages

# def balance_domains(dataset, sample_size=None, quantile=None):
def balance_domains(dataset):
    """按domain_type进行样本平衡
    
    配比原则：
    1. 大于等于最大值的一半，保持原样
    2. 小于等于最大值的一半且大于等于最大值的1/3，上采样2倍
    3. 小于等于最大值的1/3，上采样3倍
    
    Args:
        dataset: 输入数据集
        sample_size: 未使用，保留参数以维持接口兼容性
        quantile: 未使用，保留参数以维持接口兼容性
    
    Returns:
        平衡后的数据集
    """
    print("Starting balance_domains function...")
    
    # 统计各领域样本数
    print("Counting domain examples...")
    domain_examples = defaultdict(list)
    for example in tqdm(dataset, desc="Processing examples"):
        domain_examples[example['domain_type']].append(example)
    
    print("Calculating domain counts...")
    domain_counts = {k: len(v) for k, v in domain_examples.items()}
    
    # 获取最大样本数
    max_count = max(domain_counts.values())
    
    print("Balancing domains...")
    balanced_examples = []
    
    # 处理每个域的样本
    for domain, examples in domain_examples.items():
        current_count = len(examples)
        print(f"\nProcessing domain {domain} with {current_count} examples")
        
        if current_count >= max_count / 2:
            # 大于等于最大值的一半，保持原样
            balanced_examples.extend(examples)
            print(f"Domain {domain}: kept original {current_count} examples")
        
        elif current_count >= max_count / 3:
            # 在1/2到1/3之间，上采样2倍
            balanced_examples.extend(examples * 2)
            print(f"Domain {domain}: upsampled 2x to {len(examples) * 2} examples")
        
        else:
            # 小于1/3，上采样3倍
            balanced_examples.extend(examples * 3)
            print(f"Domain {domain}: upsampled 3x to {len(examples) * 3} examples")
    
    # 随机打乱最终结果
    random.shuffle(balanced_examples)
    
    # 打印平衡前后的统计信息
    print("\nDomain distribution before balancing:")
    total_before = sum(domain_counts.values())
    for domain, count in domain_counts.items():
        print(f"{domain}: {count}")
    print(f"Total examples before balancing: {total_before}")
        
    print("\nDomain distribution after balancing:")
    new_counts = defaultdict(int)
    for ex in balanced_examples:
        new_counts[ex['domain_type']] += 1
    
    total_after = sum(new_counts.values())
    for domain, count in new_counts.items():
        print(f"{domain}: {count}")
    print(f"Total examples after balancing: {total_after}")
    
    # 计算增长比例
    growth_ratio = (total_after - total_before) / total_before * 100
    print(f"\nData growth ratio: {growth_ratio:.2f}%")
    
    return balanced_examples

def main(args):
    fix_seed(seed=args.seed)

    print(f"Loading '{args.input}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input, split="train", num_proc=16)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path)
            for path in tqdm(args.input)
        ])
    print(f"Loaded '{args.input}'")

    # 首先获取所有唯一的domain类型
    domain_types = sorted(dataset.unique("domain_type"))

    # 创建ClassLabel特征
    from datasets import ClassLabel
    new_features = dataset.features.copy()
    new_features["tmp_domain_type"] = ClassLabel(names=domain_types)

    # 转换domain_type列并更新特征
    def convert_to_class_label(example):
        # 获取domain_type在排序后列表中的索引作为类别ID
        example["tmp_domain_type"] = domain_types.index(example["domain_type"])
        return example

    # 转换数据集并更新特征
    dataset = dataset.map(
        convert_to_class_label,
        desc="Converting domain types to class labels",
        num_proc=16,
        features=new_features, # 直接在map时指定新特征
    )

   # 使用临时列进行分层采样
    split_dataset = dataset.train_test_split(
        test_size=args.val_ratio,
        seed=args.seed,
        stratify_by_column='tmp_domain_type',
        shuffle=True,
    )
    train_dataset = split_dataset['train']
    val_dataset = split_dataset['test']

    # 如果不再需要tmp_domain_type列，可以删除它
    train_dataset = train_dataset.remove_columns(['tmp_domain_type'])
    val_dataset = val_dataset.remove_columns(['tmp_domain_type'])

    print(f"Split into {len(train_dataset)} train and {len(val_dataset)} validation examples")

    # 删除指定列
    if hasattr(args, 'keep_columns'):
        train_dataset = keep_columns(train_dataset, args.keep_columns)
        val_dataset = keep_columns(val_dataset, args.keep_columns)

    # 格式化数据
    start_time = time.time()
    print("Formatting examples...")
    train_formatted = [format_chat_template(ex, args.data_type, args.system_prompt) for ex in tqdm(train_dataset)]
    val_formatted = [format_chat_template(ex, args.data_type, args.system_prompt) for ex in tqdm(val_dataset)]
    print(f"Finished {time.time() - start_time:.2f}s")

    # 只对训练集进行领域平衡
    if args.balance_domains:
        train_formatted = balance_domains(train_formatted)
    
    # 保存数据
    output_dir = os.path.dirname(args.output)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 保存训练集和验证集
    for split_name, split_data in [("train", train_formatted), ("val", val_formatted)]:
        output_path = os.path.join(args.output, f"{split_name}.jsonl")
        print(f"Saving {split_name} set to {output_path}")
        try:
            save_to_jsonl(split_data, output_path)
            print(f"Successfully saved {split_name} set")
        except Exception as e:
            print(f"Error saving {split_name} set: {e}")
            raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for constructing SFT dataset.")
    parser.add_argument("--input", type=str, nargs="+", help="Path to the input datasets.")
    parser.add_argument("--output", type=str, help="Path to the output dataset.")
    # parser.add_argument('--sample_size', type=int, help='data size per source')
    parser.add_argument("--balance_domains", action="store_true", help="Whether to balance domains")
    # parser.add_argument('--quantile', default=0, type=int, help='upsample the training set with imbalanced samples by several equal parts')
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio")
    parser.add_argument("--data_type", type=str, help="data type applied in current processing stage")
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    parser.add_argument("--num_workers", type=int, default=None, help="Workers.")
    parser.add_argument("--keep_columns", type=str, nargs="+", help="Columns to keep in dataset (all other columns will be removed)")
    parser.add_argument("--system_prompt", type=str, default="You are a helpful assistant.", help="System prompt for the conversation")
    args = parser.parse_args()
    main(args)