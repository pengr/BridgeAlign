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
    best_chosen_messages = [
        {"role": "user", "content": example["reverse_instruct_best"]},
        {"role": "assistant", "content": example["refined_text"]}
    ]
    # best_rejected_messages = [
    #     {"role": "user", "content": example["reverse_instruct_best"]},
    #     {"role": "assistant", "content": example["reverse_text_best"]}
    # ]
    
    # 创建新的example字典，移除已在messages中使用的字段
    # unused_fields = {
    #     "round3_reverse_instruction", "round3_text", "round3_reverse_text",
    #     "round2_reverse_instruction", "round2_text", "round2_reverse_text",
    #     "round1_reverse_instruction", "round1_text", "round1_reverse_text",
    #     "reverse_instruction_seed", "text", "reverse_text_seed"
    # }
    
    # # 获取所有未使用字段的值
    # metadata = {k: v for k, v in example.items() if k not in unused_fields}

    if data_type == 'alignment_best_qa':
        messages = {
            "chosen_messages": best_chosen_messages,
            "rejected_messages": best_rejected_messages
        }
        return messages
    elif data_type == 'alignment_best_qa_with_score':
        delta = example['refined_text_weighted_score'] - example['reverse_text_best_weighted_score']
        messages = {
            "chosen_messages": best_chosen_messages,
            "rejected_messages": best_rejected_messages,
            "chosen_score": example['refined_text_weighted_score'],
            "rejected_score": example['reverse_text_best_weighted_score'],
            "delta": delta
        }
        return messages
    elif data_type == 'alignment_best_qa_with_score_reward':
        if example['refined_text_weighted_score'] >= example['reverse_text_best_weighted_score']:
            messages = {
                "chosen_messages": best_chosen_messages,
                "rejected_messages": best_rejected_messages
            }
        else:
            messages = {
                "chosen_messages": best_rejected_messages,
                "rejected_messages": best_chosen_messages
            }  
        return messages
    elif data_type == 'alignment_best_qa_with_simplified':
        best_rejected_messages = [
            {"role": "user", "content": example["reverse_instruct_best"]},
            {"role": "assistant", "content": example["round1_text"]}
            ]
        messages = {
            "chosen_messages": best_chosen_messages,
            "rejected_messages": best_rejected_messages
        }
        return messages
    elif data_type == 'alignment_all':
        # best_rejected_messages = [
        #     {"role": "user", "content": example["reverse_instruct_best"]},
        #     {"role": "assistant", "content": example["round1_text"]}
        #     ]
        messages = {
            "reverse_instruct_best": example["reverse_instruct_best"],
            "refined_text": example["refined_text"],
            "refined_text_weighted_score": example["refined_text_weighted_score"],
            "reverse_text_best": example["reverse_text_best"],
            "reverse_text_best_weighted_score": example["reverse_text_best_weighted_score"],
            "round1_text": example["round1_text"],
            "round1_text_weighted_score": example["round1_text_weighted_score"],
            "r1_reverse_text": example["content"],
            "r1_weighted_score": example["r1_weighted_score"]
        }
        return messages        
    elif data_type == 'alignment_pldpo':
        rewards = [
            example['refined_text_weighted_score'],
            example['reverse_text_best_weighted_score'],
            example['round1_text_weighted_score'],
            example['round1_reverse_text_weighted_score']
        ]
        rank_rewards_id = np.array(rewards, dtype=float).argsort()[::-1].tolist()
        response_mapping = {
            0: {"role": "assistant", "content": example["refined_text"]},
            1: {"role": "assistant", "content": example["reverse_text_best"]},
            2: {"role": "assistant", "content": example["round1_text"]},
            3: {"role": "assistant", "content": example["round1_reverse_text"]},
        }
        messages = {
            "messages": [best_chosen_messages[0]] + [response_mapping[idx] for idx in rank_rewards_id],
        }
        return messages
    elif data_type == 'alignment_best_qa_qwen3_30b_a3b':
        best_rejected_messages_qwen3 = [
            {"role": "user", "content": example["reverse_instruct_best"]},
            {"role": "assistant", "content": example["reverse_text_best_qwen3_nothink"]}
            ]
        messages = {
            "chosen_messages": best_chosen_messages,
            "rejected_messages": best_rejected_messages_qwen3
        }
        return messages
    elif data_type == 'alignment_best_qa_qwen3_30b_a3b_iter_step1':
        if len(example["reverse_text_best_iter_step1_nothink"]) < 1:
            print("ERROR!")
        best_rejected_messages_qwen3 = [
            {"role": "user", "content": example["reverse_instruct_best"]},
            {"role": "assistant", "content": example["reverse_text_best_iter_step1_nothink"]}
            ]
        messages = {
            "chosen_messages": best_chosen_messages,
            "rejected_messages": best_rejected_messages_qwen3
        }
        return messages
    elif data_type == 'alignment_best_qa_qwen3_30b_a3b_iter_step2':
        if len(example["reverse_text_best_iter_step2_nothink"]) < 1:
            print("ERROR!")
        best_rejected_messages_qwen3 = [
            {"role": "user", "content": example["reverse_instruct_best"]},
            {"role": "assistant", "content": example["reverse_text_best_iter_step2_nothink"]}
            ]
        messages = {
            "chosen_messages": best_chosen_messages,
            "rejected_messages": best_rejected_messages_qwen3
        }
        return messages
    elif data_type == 'sft_best_qa':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruct_best"]},
                {"role": "assistant", "content": example["refined_text"]}
            ]
        }
        return messages
    elif data_type == 'sft_best_machine_qa':
        if len(example["reverse_instruct_best"]) < 0 or len(example["reverse_text_best"]) < 0:
            return {"messages":[]}
        messages = {
            "messages": [
                # {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruct_best"]},
                {"role": "assistant", "content": example["reverse_text_best"]}
            ]
        }
        return messages
    elif data_type == 'sft_best_machine_teacher_qa':
        # if len(example["reverse_instruct_best"]) < 0 or len(example["reverse_text_best"]) < 0:
        #     return {"messages":[]}
        messages = {
            "messages": [
                # {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruct_best"]},
                {"role": "assistant", "content": example["reverse_text_teacher"]}
            ]
        }
        return messages
    elif data_type == 'sft_best_machine_teacher_qa':
        messages = {
            "messages": [
                {"role": "user", "content": example["reverse_instruct_best"]},
                {"role": "assistant", "content": example["reverse_text_teacher"]}
            ]
        }
        return messages
    elif data_type == 'sft_best_machine_qa_r1_api':
        # if len(example["reverse_instruct_best"]) < 0 or len(example["conet"]) < 0:
        #     return {"messages":[]}
        messages = {
            "messages": [
                {"role": "user", "content": example["reverse_instruct_best"]},
                # {"role": "assistant", "content": example["content"]}l['reasoning_content']
                {"role": "assistant", "content": "<think>\n" + example["reasoning_content"] + "\n</think>\n\n" + example["content"]}

            ]
        }
        return messages
    elif data_type == 'sft_best_machine_qa_qwen3_30b_a3b':
        messages = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruct_best"]},
                {"role": "assistant", "content": example["reverse_text_best_qwen3_nothink"]}
            ]
        }
        return messages
    elif data_type == 'sft_best_machine_qa_qwen3_think':
        messages = {
            "messages": [
                {"role": "user", "content": example["reverse_instruct_best"]+ " /no_think"},
                {"role": "assistant", "content": "<think>\n\n</think>\n\n" + example["reverse_text_best"]}
            ]
        }
        return messages
    elif data_type == 'sft_best_machine_qa_qwen3_distill_think':
        messages = {
            "messages": [
                {"role": "user", "content": example["reverse_instruct_best"]+ " /no_think"},
                {"role": "assistant", "content": "<think>\n\n</think>\n\n" + example["reverse_text_best_qwen3_nothink"]}
            ]
        }
        return messages
    elif data_type == 'cpt_refined_text':
        messages = {
            "text": example["refined_text"]
        }
        return messages
    elif data_type == 'cpt_reverse_text':
        messages = {
            "text": example["reverse_text_best"]
        }
        return messages
    elif data_type == 'cpt_reverse_qa':
        messages = {
            "text": example["reverse_instruct_best"] + '\n' + example["reverse_text_best"]
        }
        return messages
def format_examples(dataset, data_type, system_prompt, num_workers=16):
    """使用dataset.map进行并行处理的包装函数"""
    def _format(example):
        formatted = format_chat_template(example, data_type, system_prompt)
        return formatted
    
    # 使用可配置的进程数
    formatted_dataset = dataset.map(
        _format,
        num_proc=num_workers,
        desc="Formatting examples",
        remove_columns=dataset.column_names
    )
    # formatted_dataset = formatted_dataset.filter(
    #         lambda x: len(x["messages"])>0,
    #         num_proc=16
    #     )
    if data_type == 'alignment_best_qa_with_score':
        formatted_dataset = formatted_dataset.filter(
            lambda x: x["delta"]>0,
            num_proc=16
        )
        # formatted_dataset = formatted_dataset.sort(column_names="delta", reverse=True)
    return formatted_dataset.to_list()

def balance_domains(dataset):
    """按domains进行样本平衡
    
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
        domain_examples[example['domain']].append(example)
    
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
    dataset = dataset.shard(args.shard[0], args.shard[1], contiguous=True)
    # dataset = dataset.shard(args.shard1[0], args.shard1[1], contiguous=True)
    # 首先获取所有唯一的domain类型
    domain_types = sorted(dataset.unique("domain"))

    # 创建ClassLabel特征
    from datasets import ClassLabel
    new_features = dataset.features.copy()
    new_features["tmp_domain"] = ClassLabel(names=domain_types)

    # 转换domain_type列并更新特征
    def convert_to_class_label(example):
        # 获取domain_type在排序后列表中的索引作为类别ID
        example["tmp_domain"] = domain_types.index(example["domain"])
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
        stratify_by_column='tmp_domain',
        shuffle=True,
    )
    train_dataset = split_dataset['train']
    val_dataset = split_dataset['test']

    # 如果不再需要tmp_domain列，可以删除它
    train_dataset = train_dataset.remove_columns(['tmp_domain'])
    val_dataset = val_dataset.remove_columns(['tmp_domain'])

    print(f"Split into {len(train_dataset)} train and {len(val_dataset)} validation examples")

    # 删除指定列
    if hasattr(args, 'keep_columns'):
        train_dataset = keep_columns(train_dataset, args.keep_columns)
        val_dataset = keep_columns(val_dataset, args.keep_columns)

    # 格式化数据
    start_time = time.time()
    print("Formatting examples...")
    # train_formatted = [format_chat_template(ex, args.data_type, args.system_prompt) for ex in tqdm(train_dataset)]
    # val_formatted = [format_chat_template(ex, args.data_type, args.system_prompt) for ex in tqdm(val_dataset)]
    train_formatted = format_examples(train_dataset, args.data_type, args.system_prompt, args.num_workers)
    val_formatted = format_examples(val_dataset, args.data_type, args.system_prompt, args.num_workers)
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