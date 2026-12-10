import json
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np

ds = load_dataset('xx/data/base/MagpieLM-SFT-Data-v0.1/', split='train')
train_samples = 250000
eval_samples = 5000
ds = ds.shuffle(seed=42)

train_set = []
eval_set = []
counter = 0
tokenizer = AutoTokenizer.from_pretrained("xx/checkpoints/base/Qwen3-8B-Base", padding_side="left", use_fast=True)
l_list = []
for example in tqdm(ds):
  l_m = []
  length = 0
  user_content = example["instruction"]
  ass_content = example["response"]
  # l_m.append({"role": "system", "content": "You are a helpful assistant."})
  l_m.append({"role": "user", "content": user_content})
  l_m.append({"role": "assistant", "content": ass_content})
  if len(train_set) < train_samples:
    train_set.append({"messages": l_m})
  else:
    eval_set.append({"messages": l_m})
    length += len(tokenizer(ass_content, truncation=False, add_special_tokens=False).input_ids)
    length += len(tokenizer(user_content, truncation=False, add_special_tokens=False).input_ids)
    l_list.append(length)

  if len(eval_set) == eval_samples:
    break
a = np.array(l_list)
print("MAX LENGTH:" + str(a.max()))
print("MAX LENGTH:" + str(np.percentile(a, 99)))

assert len(train_set) == train_samples
assert len(eval_set) == eval_samples
print("Train set size: ", len(train_set))
print("Eval set size: ", len(eval_set))

with open('/path/to/data/BridgeAlign/Slimpajama-627B-v3/sft/baseline/Magpie/magpie_train_250k.jsonl', 'w', encoding='utf-8') as f:
  for i in train_set:
    json.dump(i, f, ensure_ascii=False)
    f.write('\n')

with open('/path/to/data/BridgeAlign/Slimpajama-627B-v3/sft/baseline/Magpie/magpie_eval_5k.jsonl', 'w', encoding='utf-8') as f:
  for i in eval_set:
    json.dump(i, f, ensure_ascii=False)
    f.write('\n')