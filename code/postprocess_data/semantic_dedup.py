import os
import random
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
import argparse
import json
from tqdm import tqdm
import functools
from datasets import load_from_disk, load_dataset, concatenate_datasets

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

def semantic_similarity(args, model, pool, examples):
    batch_emd = model.encode_multi_process(examples[args.input_field], pool, show_progress_bar=True)
    batch_emd = torch.from_numpy(batch_emd).cuda()
    batch_emd =  torch.nn.functional.normalize(batch_emd, dim=1)
    similarities = torch.matmul(batch_emd, batch_emd.T)
    # print(similarities)
    output = [True] * batch_emd.shape[0]
    # print(output)
    for i in range(len(examples)):
        if output[i] == True:
            for j in range(i+1, len(examples)):
                if similarities[i][j] > args.threshold:
                    output[j] = False
    # print(output)
    examples['semantic_dedup'] = output
    return examples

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
    print(len(dataset))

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
            sampled_indices.extend(random.sample(segment_indices, min(1000 // num_segments, len(segment_indices))))
        dataset = dataset.select(sampled_indices)

    if args.gpu_rank: os.environ['CUDA_VISIBLE_DEVICES'] = ",".join(map(str, args.gpu_rank))
    model = SentenceTransformer(args.model_name_or_path)
    pool = model.start_multi_process_pool()

    inferenced_dataset = dataset.map(
        functools.partial(semantic_similarity, args, model, pool),
        batched=True,
        batch_size=len(dataset), # args.batch_size
        remove_columns=args.remove_column_names,
        num_proc=1,
    )   

    inferenced_dataset = inferenced_dataset.filter(
        lambda x: x['semantic_dedup'],
        num_proc=1,
    )
    print(str(len(inferenced_dataset))+"samples Kept.")
    print(f"Saving to '{args.output_path}'...")
    if args.save_format == 'arrow':          # 使用原有的 arrow 格式保存
        os.makedirs(args.output_path, exist_ok=True)
        inferenced_dataset.save_to_disk(args.output_path, num_proc=args.save_workers)
        print(f"Saved to '{args.output_path}' in arrow format")
    elif args.save_format == 'json':         # 保存为 JSON 格式
        json_path = args.output_path + '.json' if not args.output_path.endswith('.json') else args.output_path
        save_to_json(inferenced_dataset, json_path, args.ignore_columns)
        print(f"Saved to '{json_path}' in JSON format")
    else:
        raise ValueError(f"Unsupported save format: {args.save_format}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone (single-node & multi-GPU) vllm inference")
    ## Path and Field
    parser = argparse.ArgumentParser(description="Similarity Calculation Manager.")
    parser.add_argument("--model_name_or_path", type=str, default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--input_path", type=str, nargs="+", help="input data path.")
    parser.add_argument('--output_path', type=str, help='standalone inferenced data path.')
    parser.add_argument('--input_field', type=str, help='input field.')
    parser.add_argument('--seed', default=None, type=int, help='seed size')
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    parser.add_argument("--threshold", type=float, default=0.9, help="Semantic threshold for the similarity search.")
    # parser.add_argument("--distance_distance_threshold", type=float, default=0.05, help="distance_threshold for the similarity search.")

    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove.")

    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size for the map function.") ## 直接选择数据集全集最快 
    parser.add_argument('--save_workers', default=1, type=int, help='number of huggingface save processes')
    parser.add_argument("--shard", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--shard1", type=int, nargs=2, default=[1, 0], help="Pick a shard of the dataset")
    parser.add_argument("--gpu_rank", type=int, nargs="+", default=None, help="Assigned CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--debug_prompt", action="store_true", help="Debugging prompt options.")
    parser.add_argument("--save_format", type=str, choices=['arrow', 'json'], default='arrow', help="Format to save the dataset (arrow or json)" )
    parser.add_argument("--ignore_columns", type=str, nargs="+", default=None, help="Columns to ignore when saving to JSON" )
    
    # System Settings
    # parser.add_argument("--device", type=int, default=0)

    args = parser.parse_args()
    main(args)