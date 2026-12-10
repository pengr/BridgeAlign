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

def encode_and_compute_multi_process(args, model, pool, examples):
    best_emd = model.encode_multi_process(examples['reverse_instruction_seed'], show_progress_bar=True, pool=pool, batch_size=8, chunk_size=32)
    good_emd = model.encode_multi_process(examples['round1_reverse_instruction'], show_progress_bar=True, pool=pool, batch_size=8, chunk_size=32)
    fair_emd = model.encode_multi_process(examples['round2_reverse_instruction'], show_progress_bar=True, pool=pool, batch_size=8, chunk_size=32)
    vanilla_emd =model.encode_multi_process(examples['round3_reverse_instruction'], show_progress_bar=True, pool=pool, batch_size=8, chunk_size=32)

    best_emd = torch.from_numpy(best_emd).cuda()
    good_emd = torch.from_numpy(good_emd).cuda()
    fair_emd = torch.from_numpy(fair_emd).cuda()
    vanilla_emd = torch.from_numpy(vanilla_emd).cuda()

    all_emd = torch.stack([best_emd, good_emd, fair_emd, vanilla_emd], dim=1)
    all_emd_norm =  torch.nn.functional.normalize(all_emd, dim=2)
    scores = torch.einsum('ijk,ilk->ijl', all_emd_norm, all_emd_norm)
    examples[args.output_field] = [1-score for score in scores]
    return examples

def encode_and_compute(args, model, examples):
    best_emd = model.encode(examples['reverse_instruction_seed'], convert_to_tensor=True, show_progress_bar=True)
    good_emd = model.encode(examples['round1_reverse_instruction'], convert_to_tensor=True, show_progress_bar=True)
    fair_emd = model.encode(examples['round2_reverse_instruction'], convert_to_tensor=True, show_progress_bar=True)
    vanilla_emd = model.encode(examples['round3_reverse_instruction'], convert_to_tensor=True, show_progress_bar=True)

    all_emd = torch.stack([best_emd, good_emd, fair_emd, vanilla_emd], dim=1)
    all_emd_norm =  torch.nn.functional.normalize(all_emd, dim=2)
    scores = torch.einsum('ijk,ilk->ijl', all_emd_norm, all_emd_norm)
    examples[args.output_field] = [1-score for score in scores]
    # print("---"*30)
    # print(scores)
    # print("---"*30)
    # print(examples[args.output_field])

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
    inferenced_dataset= dataset.map(
        functools.partial(encode_and_compute_multi_process, args, model, pool),
        batched=True,
        batch_size=args.batch_size, #  len(dataset)
        remove_columns=args.remove_column_names,
        num_proc=1,
    )
    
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
    parser.add_argument('--seed', default=None, type=int, help='seed size')
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
    # parser.add_argument("--encoding_batch_size", type=int, default=65536, help="Batch size for encoding the sentences.")
    # parser.add_argument("--distance_distance_threshold", type=float, default=0.05, help="distance_threshold for the similarity search.")

    parser.add_argument("--remove_column_names", type=str, nargs="+", default=None, help="Columns to remove.")
    parser.add_argument("--output_field", type=str, default="llm_response", help="Output Field in the dataset.")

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