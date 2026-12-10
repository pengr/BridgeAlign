import json
import numpy as np

path = 'xx/Slimpajama-627B/debug_prompt/reverse_instruct/four_scores.json'
system_prompt = "You are a helpful assistant."
cold_start_output_path = 'xx/rl/DPO/cold_start_dataset.jsonl'
dpo1_output_path = 'xx/rl/DPO/dpo1_dataset.jsonl'
dpo2_output_path = 'xx/rl/DPO/dpo2_dataset.jsonl'

with open(path, 'r') as f:
    data = json.load(f)
    for i in range(len(data)):
        example = data[i]
        chosen_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example["reverse_instruction_vanilla_gen"]},
            {"role": "assistant", "content": example["round3_text"]},
            {"role": "user", "content": example["reverse_instruction_fair_gen"]},
            {"role": "assistant", "content": example["round2_text"]},
            {"role": "user", "content": example["reverse_instruction_good_gen"]},
            {"role": "assistant", "content": example["round1_text"]},
            {"role": "user", "content": example["reverse_instruction_best_gen"]},
            {"role": "assistant", "content": example["text"]},
        ]
        rejected_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example["reverse_instruction_vanilla_gen"]},
            {"role": "assistant", "content": example["vanilla_text_reverse_gen"]},
            {"role": "user", "content": example["reverse_instruction_fair_gen"]},
            {"role": "assistant", "content": example["fair_text_reverse_gen"]},
            {"role": "user", "content": example["reverse_instruction_good_gen"]},
            {"role": "assistant", "content": example["good_text_reverse_gen"]},
            {"role": "user", "content": example["reverse_instruction_best_gen"]},
            {"role": "assistant", "content": example["best_text_reverse_gen"]},
        ]
        rewards = [example["weighted_score"], example["weighted_score_round1"], example["weighted_score_round2"], example["weighted_score_round3"]]
        rank_rewards_id = np.array(rewards, dtype=float).argsort()[::-1].tolist()
        response_mapping = {
            0: chosen_messages[8],
            1: chosen_messages[6],
            2: chosen_messages[4],
            3: chosen_messages[2]
        }
        cold_start_data = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": example["reverse_instruction_best_gen"]},
                {"role": "assistant", "content": example["text"]}
            ]
        }
        dpo1_data = {
            "chosen_messages": chosen_messages,
            "rejected_messages": rejected_messages,
        }
        dpo2_data = {
            "chosen_messages": chosen_messages,
            "rejected_messages": rejected_messages,
        }

        with open(cold_start_output_path, 'a') as f:
            f.write(json.dumps(cold_start_data) + '\n')
        with open(dpo1_output_path, 'a') as f:
            f.write(json.dumps(dpo1_data) + '\n')
        with open(dpo2_output_path, 'a') as f:
            f.write(json.dumps(dpo2_data) + '\n')