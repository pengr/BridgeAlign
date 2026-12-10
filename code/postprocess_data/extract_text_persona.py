import os
import re
import random
from datasets import load_dataset
import argparse
import json
from tqdm import tqdm
import functools
from datasets import load_from_disk, load_dataset, concatenate_datasets
system_prompt = "{Author's Characteristics}\n{Instruction}"

system_prompt_round3 = "{Persona}"


def clean_json_string(json_str):
    # 移除或替换控制字符
    json_str = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', json_str)
    return json_str

def re_text_josn(input_text):
    prex = "\"text\": \""
    if input_text.find(prex) != -1:
        pre = input_text.split(prex)[1]
        post = pre.split("\"}")[0]
        return post, True
    else:            
        print(input_text)
        return "", False
def extract_ins_ac_wojson(text: str):
    ins_start = text.find(f'Instruction')
    if ins_start != -1:
        ac_start = text.find("Author's Characteristics", ins_start)
        if ac_start != -1:
            instruction = text[ins_start+15:ac_start-2].strip()
            ac = text[ac_start+28:].strip()
            return {"Instruction":instruction, "Author's Characteristics":ac}, True
    return {}, False

def extract_ins_wojson(text: str):
    ins_start = text.find(f'Persona')
    if ins_start != -1:
        ins_end = text.find("}", ins_start)
        Persona = text[ins_start+11:ins_end].strip()
        return {"Persona":Persona}, True
    return {}, False

def extract_ins_round3(text: str):
    json_match = re.search(r'\{.*\}', text, re.DOTALL)
    if json_match:
        json_content = json_match.group(0)
        try:
            ins_js = json.loads(json_content)
            if "Persona" in ins_js:
                return ins_js, True
            else:
                return ins_js, False
        except:
            return extract_ins_wojson(json_content)
    else:
        return extract_ins_wojson(text)

def extract_instruction(input_text):
    # try:
    json_match = re.search(r'\{.*\}', input_text, re.DOTALL)
    if json_match:
        json_content = json_match.group(0)
        try:
            reverse_instruction = json.loads(json_content)
            return reverse_instruction, True
        except json.decoder.JSONDecodeError:
            return extract_ins_ac_wojson(input_text)
        # reverse_instruction["Instruction"]
        # reverse_instruction["Author's Characteristics"]
        if "Instruction" in reverse_instruction and "Author's Characteristics" in reverse_instruction:
            return reverse_instruction, True
        else: 
            return reverse_instruction, False
    else:
        # print(input_text)
        return extract_ins_ac_wojson(input_text)
    # except:
    #     return False
def transformer_instruction(target_fields, examples):
    for field in target_fields:
        output = []
        field_filtered = []
        for text in examples[field]:
            if field in ("round3_reverse_instruction", "reverse_instruction_seed_new"):
                post_json, post_bool = extract_ins_wojson(text)
                if post_bool:
                    if type(post_json['Persona']) != type("s"):
                        post_text = ""
                        post_bool = False
                    else:
                        post_text = system_prompt_round3.replace("{Persona}", post_json['Persona'])
                else:
                    post_text = ""
            else:
                post_json, post_bool = extract_instruction(text)
                if post_bool:
                    post_text = system_prompt.replace("{Instruction}", post_json['Instruction']).replace("{Author's Characteristics}", post_json["Author's Characteristics"])
                else:
                    post_text = ""
            output.append(post_text)
            field_filtered.append(post_bool)
        examples[f"{field}_new"] = output
        examples[f"{field}_filtered"] = field_filtered
    return examples

def extract_text(input_text):
    start_index = input_text.find('{')
    end_index = input_text.find('}')
    if start_index != -1 and end_index != -1 and start_index < end_index:
        json_str = clean_json_string(input_text[start_index:end_index + 1])
    elif start_index != -1 and end_index==-1:
        json_str = clean_json_string(input_text[start_index:]+'"}')
    else:
        return "", False
    try:
        return json.loads(json_str)['text'], True
    except:
        try:
            return re_text_josn(json_str)
        except:
            # print(json_str)
            return json_str, False

def transformer_text(target_fields, examples):
    for field in target_fields:
        output = []
        field_filtered = []
        for text in examples[field]:
            post_text, post_bool = extract_text(text)
            output.append(post_text)
            field_filtered.append(post_bool)
        examples[field] = output
        examples[f"{field}_filtered"] = field_filtered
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
    inferenced_dataset = dataset
    # ins_fields = ["reverse_instruction_seed", "round1_reverse_instruction", "round2_reverse_instruction"]
    ins_fields = ["reverse_instruction_seed_new"]
    # ins_fields = ["reverse_instruction_seed", "round1_reverse_instruction", "round2_reverse_instruction", "round3_reverse_instruction"]
    inferenced_dataset = inferenced_dataset.map(
        functools.partial(transformer_instruction, ins_fields),
        batched=True,
        batch_size=args.batch_size,
        remove_columns=args.remove_column_names,
        num_proc=16
    )   
    for field in ins_fields:
        inferenced_dataset = inferenced_dataset.filter(
            lambda x: x[field+'_filtered'],
            num_proc=16
        )
    # target_fields = ["round1_text", "round2_text", "round3_text", "reverse_text_seed", "round1_reverse_text", "round2_reverse_text"]

    # # target_fields = ["round1_text", "round2_text", "round3_text", "reverse_text_seed", "round1_reverse_text", "round2_reverse_text", "round3_reverse_text"]
    # inferenced_dataset = dataset.map(
    #     functools.partial(transformer_text, target_fields),
    #     batched=True,
    #     batch_size=args.batch_size,
    #     remove_columns=args.remove_column_names,
    #     num_proc=16
    # )   

    # for field in tqdm(target_fields):
    #   inferenced_dataset = inferenced_dataset.filter(
    #       lambda x: x[field+'_filtered'],
    #       num_proc=16
    #   )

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
    parser.add_argument("--input_path", type=str, nargs="+", help="input data path.")
    parser.add_argument('--output_path', type=str, help='standalone inferenced data path.')
    parser.add_argument("--json", action="store_true", help="Input is json dataset.")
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