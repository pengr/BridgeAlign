import json
from tqdm import tqdm
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

ds = load_dataset('xx/data/base/SynthQuestions/', split='synthquestions', streaming=True)
train_samples = 250000
eval_samples = 5000
ds = ds.shuffle(seed=42, buffer_size=100)
tokenizer = AutoTokenizer.from_pretrained("xx/checkpoints/base/Qwen3-8B-Base", padding_side="left", use_fast=True)

train_set = []
eval_set = []
counter = 0
for example in tqdm(ds):
  l_m = []
  if len(example['message']) < 2:
    counter += 1
    continue
  for item in example['message']:
    if item["role"] == "user":
      user_content = item["content"]
    if item["role"] == "assistant":
      ass_content = item["content"]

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
print(counter)
assert len(train_set) == train_samples
assert len(eval_set) == eval_samples
print("Train set size: ", len(train_set))
print("Eval set size: ", len(eval_set))

with open('/path/to/data/BridgeAlign/Slimpajama-627B-v3/sft/baseline/SynthQuestions/synquestion_train_250k.jsonl', 'w', encoding='utf-8') as f:
  for i in train_set:
    json.dump(i, f, ensure_ascii=False)
    f.write('\n')

with open('/path/to/data/BridgeAlign/Slimpajama-627B-v3/sft/baseline/SynthQuestions/synquestion_eval_5k.jsonl', 'w', encoding='utf-8') as f:
  for i in eval_set:
    json.dump(i, f, ensure_ascii=False)
    f.write('\n')