import argparse
from datasets import load_dataset, concatenate_datasets
import json
from tqdm import tqdm

def process_and_filter_fields(example):
    """处理单个样本，只保留指定的字段"""
    return {
        "text": example["text"],
        "source": example["metadata"]["source"],
        "document_position": example["metadata"]["document_position"],
        "document_index": example["metadata"]["document_index"],
        "length": example["metadata"]["length"],
        "language": example["metadata"]["language"],
        "language_score": example["metadata"]["language_score"]
    }

def main(args):
    """Main function to process and merge JSONL files."""
    
    print(f"Loading '{args.input}'...")
    if args.json:
        dataset = load_dataset("json", data_files=args.input, split="train", num_proc=args.num_workers)
    else:
        dataset = concatenate_datasets([
            load_from_disk(path)
            for path in tqdm(args.input)
        ])
    print(f"Loaded '{args.input}'")
    
    dataset = dataset.map(
        process_and_filter_fields,
        remove_columns=dataset.column_names
    )

    print(f"Saving merged and processed dataset to '{args.output}'...")
    
    # 将处理后的数据集保存为单个JSONL文件
    with open(args.output, 'w', encoding='utf-8') as f:
        for item in tqdm(dataset):
            json.dump(item, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"Successfully saved to '{args.output}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for merging and processing JSONL files.")
    parser.add_argument("--input", type=str, nargs="+", help="Path to the input JSONL files.")
    parser.add_argument("--output", type=str, help="Path to the output merged JSONL file.")
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    parser.add_argument("--num_workers", type=int, default=16, help="Workers.")
    args = parser.parse_args()
    main(args)
