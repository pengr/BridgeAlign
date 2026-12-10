import argparse
import os
import logging
import json 
from datasets import load_dataset, Dataset, IterableDataset
from transformers import (
    AutoModelForCausalLM,
    BaseImageProcessor,
    FeatureExtractionMixin,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    AutoTokenizer
)
from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig
import torch
from accelerate import Accelerator,InitProcessGroupKwargs,PartialState
from datetime import timedelta
from trl.data_utils import maybe_apply_chat_template, maybe_extract_prompt
from typing import Union
import subprocess
import math

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
)

def parse_args():
    parser = argparse.ArgumentParser(description="Run a three-stage training pipeline (SFT -> DPO Turn 1 -> DPO Multi-Turn)")

    parser.add_argument("--output_sft_model_path", type=str, required=True, help="Path to save the SFT model.")
    parser.add_argument("--output_dpo1_model_path", type=str, required=True, help="Path to save the first DPO model.")
    parser.add_argument("--output_dpo2_model_path", type=str, required=True, help="Path to save the second DPO model.")

    # Adjusted requirements based on direct loading
    parser.add_argument("--dpo1_train_dataset_path", type=str, help="Path to the first DPO train dataset (jsonl). Required if running 'dpo1' stage.")
    parser.add_argument("--dpo2_train_dataset_path", type=str, help="Path to the second DPO train dataset (jsonl). Required if running 'dpo2' stage.")
    parser.add_argument("--dpo1_eval_dataset_path", type=str, help="Path to the first DPO eval dataset (jsonl). Required if running 'dpo1' stage.")
    parser.add_argument("--dpo2_eval_dataset_path", type=str, help="Path to the second DPO train dataset (jsonl). Required if running 'dpo2' stage.")

    parser.add_argument("--stages_to_run", type=str, nargs='+', default=["sft", "single-turn", "multi-turn"],
                        choices=["sft", "single-turn", "multi-turn"], help="Which training stages to execute.")

    parser.add_argument("--num_train_epochs_dpo", type=float, default=1.0, help="Number of epochs for each DPO stage.")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2, help="Batch size per GPU for training (adjust based on GPU memory).")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Number of steps to accumulate gradients (effective batch size = batch_size * grad_accum * num_gpus).")

    parser.add_argument("--learning_rate_dpo", type=float, default=7e-7, help="Learning rate for DPO (often requires much lower LR).")
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine", help="Learning rate scheduler type (e.g., 'linear', 'cosine').")
    parser.add_argument("--warmup_ratio", type=float, default=0.03, help="Warmup ratio for learning rate scheduler.")
    parser.add_argument("--logging_steps", type=int, default=10, help="Log training information every X global steps.")
    parser.add_argument("--save_strategy", type=str, default="epoch", help="Save strategy ('steps', 'epoch', 'no').")
    parser.add_argument("--save_steps", type=int, default=500, help="Save checkpoint every X global steps (if save_strategy='steps').")
    parser.add_argument("--eval_strategy", type=str, default="epoch", help="Eval strategy ('steps', 'epoch', 'no').")
    parser.add_argument("--eval_steps", type=int, default=500, help="Eval checkpoint every X global steps (if eval_strategy='steps').")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1, help="Eval checkpoint every X global steps (if eval_strategy='steps').")
    parser.add_argument("--save_total_limit", type=int, default=1, help="Limit the total number of saved checkpoints (set to None for unlimited).")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length for tokenizer.")
    parser.add_argument("--gradient_checkpointing", action='store_true', help="Enable gradient checkpointing to save memory.")
    parser.add_argument("--bf16", action='store_true', help="Enable BF16 training (requires Ampere+ GPU).")
    parser.add_argument("--fp16", action='store_true', help="Enable FP16 training (can be less stable than BF16).")
    parser.add_argument("--report_to", type=str, default="tensorboard", help="Report metrics to ('wandb', 'tensorboard', 'none').")
    parser.add_argument("--deepspeed_config", type=str, default=None, help="Path to DeepSpeed config file (optional).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--dpo_beta", type=float, default=0.1, help="Beta parameter for DPO loss.")
    parser.add_argument("--max_prompt_length", type=int, default=1024, help="Maximum prompt length in tokens for DPO.")
    parser.add_argument("--max_completion_length", type=int, default=1024, help="Maximum completion length (response) in tokens for DPO.")
    parser.add_argument("--dataset_num_proc", type=int, default=16, help="Maximum target length (response) in tokens for DPO.")
    parser.add_argument("--load_best_model_at_end", default=False, type=lambda x: (str(x).lower() == 'true'))

    args = parser.parse_args()

    if "sft" in args.stages_to_run and not args.cold_start_train_dataset_path:
        parser.error("--cold_start_train_dataset_path is required when running the 'sft' stage.")
    if "dpo1" in args.stages_to_run and not args.dpo1_train_dataset_path:
        parser.error("--dpo1_train_dataset_path is required when running the 'dpo1' stage.")
    if "dpo2" in args.stages_to_run and not args.dpo2_train_dataset_path:
        parser.error("--dpo2_train_dataset_path is required when running the 'dpo2' stage.")
    if args.bf16 and args.fp16:
        parser.error("Cannot enable both --bf16 and --fp16.")

    return args

def add_no_think_tokens_multi_turn(messages):
    #不带system prompt了
    tmp_messages = []
    for message in messages:
        if message['role'] == 'user':
            tmp_messages.append({'role':'user','content':message['content']+'/no_think'})
        if message['role'] == 'assistant':
            tmp_messages.append({'role':'assistant','content':'<think>/n/n</think>'+message['content']})
    
    return tmp_messages

def create_dpo1_generator(file_path: str, tokenizer: AutoTokenizer):
    """
    Generator function for DPO stage 1.
    Processes single turns from the input JSONL file.
    Yields dictionaries of {"chosen": str, "rejected": str}
    where strings are formatted by tokenizer.apply_chat_template.
    """
    logging.info(f"Starting DPO1 generator for file: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                data = json.loads(line)
                if 'templates' in data and isinstance(data['templates'], dict):
                    messages_data = data['templates']
                else:
                    messages_data = data 

                chosen_messages = messages_data.get("chosen_messages")
                chosen_messages = add_no_think_tokens_multi_turn(chosen_messages)
                rejected_messages = messages_data.get("rejected_messages")
                rejected_messages = add_no_think_tokens_multi_turn(rejected_messages)

                if not chosen_messages or not rejected_messages:
                    logging.warning(f"DPO1 Gen (L{line_num+1}): Skipping line due to missing 'chosen_messages' or 'rejected_messages': {line.strip()[:100]}...")
                    continue

                system_prompt_msg = None
                if chosen_messages[0].get("role") == "system":
                    system_prompt_msg = chosen_messages[0]
                    start_index = 1
                else:
                    start_index = 0

                for i in range(start_index, len(chosen_messages) - 1, 2):
                    if (i + 1 < len(chosen_messages) and
                        chosen_messages[i].get("role") == "user" and
                        chosen_messages[i+1].get("role") == "assistant" and
                        i + 1 < len(rejected_messages) and
                        rejected_messages[i].get("role") == "user" and 
                        rejected_messages[i+1].get("role") == "assistant"):

                        prompt_context_messages = []
                        if system_prompt_msg:
                            prompt_context_messages.append(system_prompt_msg)
                        prompt_messages_for_template = prompt_context_messages + chosen_messages[start_index : i+1]

                        chosen_full_turn = prompt_messages_for_template + [chosen_messages[i+1]]
                        rejected_full_turn = prompt_messages_for_template[:-1] + [rejected_messages[i], rejected_messages[i+1]]

                        try:
                            chosen_str = tokenizer.apply_chat_template(chosen_full_turn, tokenize=False, add_generation_prompt=False)
                            rejected_str = tokenizer.apply_chat_template(rejected_full_turn, tokenize=False, add_generation_prompt=False)
                            yield {"chosen": chosen_str, "rejected": rejected_str}
                        except Exception as e:
                            logging.warning(f"DPO1 Gen (L{line_num+1}, Turn {i//2}): Error applying chat template: {e}. Chosen: {chosen_full_turn}, Rejected: {rejected_full_turn}")
                            continue 
                    else:
                        logging.warning(f"DPO1 Gen (L{line_num+1}): Skipping turn at index {i} due to unexpected role sequence or length mismatch in: {line.strip()[:100]}...")
                        break 
            except json.JSONDecodeError:
                logging.warning(f"DPO1 Gen (L{line_num+1}): Skipping invalid JSON line: {line.strip()[:100]}...")
            except Exception as e:
                logging.warning(f"DPO1 Gen (L{line_num+1}): Skipping line due to error: {e} - Line: {line.strip()[:100]}...")
    logging.info(f"Finished DPO1 generator for file: {file_path}")

def create_dpo2_generator(file_path: str, tokenizer: AutoTokenizer):
    """
    Generator function for DPO stage 2.
    Processes multi-turn conversations from the input JSONL file.
    Yields dictionaries of {"chosen": list_of_msgs, "rejected": list_of_msgs}
    The DPOTrainer will handle apply_chat_template internally.
    """
    logging.info(f"Starting DPO2 generator for file: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                data = json.loads(line)
                if 'templates' in data and isinstance(data['templates'], dict):
                    messages_data = data['templates']
                else:
                    messages_data = data

                chosen_messages = messages_data.get("chosen_messages")
                chosen_messages = add_no_think_tokens_multi_turn(chosen_messages)
                rejected_messages = messages_data.get("rejected_messages")
                rejected_messages = add_no_think_tokens_multi_turn(rejected_messages)

                if not chosen_messages or not rejected_messages:
                    logging.warning(f"DPO2 Gen (L{line_num+1}): Skipping line due to missing 'chosen_messages' or 'rejected_messages': {line.strip()[:100]}...")
                    continue

                yield {
                    "chosen": chosen_messages,    
                    "rejected": rejected_messages 
                }

            except json.JSONDecodeError:
                logging.warning(f"DPO2 Gen (L{line_num+1}): Skipping invalid JSON line: {line.strip()[:100]}...")
            except Exception as e:
                logging.warning(f"DPO2 Gen (L{line_num+1}): Skipping line due to error: {e} - Line: {line.strip()[:100]}...")
    logging.info(f"Finished DPO2 generator for file: {file_path}")


def get_max_step(data_path,gpus_num,batch_size,grad_accum_steps,multi):
    samples_num = subprocess.run(['wc', '-l', data_path], stdout=subprocess.PIPE, text=True).stdout.split()[0]
    samples_num = int(samples_num)
    return math.ceil(samples_num*multi/(gpus_num*grad_accum_steps*batch_size))


def main():
    args = parse_args()
    init_proc = InitProcessGroupKwargs(timeout=timedelta(seconds=180000))
    accelerator = Accelerator(kwargs_handlers=[init_proc])
    logging.info(f"Accelerator initialized. Distributed type: {accelerator.distributed_type}, Num processes: {accelerator.num_processes}, Process index: {accelerator.process_index}, Device: {accelerator.device}")

    logging.info(f"Starting training pipeline with args: {args}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dpo1 = "single-turn" in args.stages_to_run
    run_dpo2 = "multi-turn" in args.stages_to_run

    # --- DPO Stage 1 ---
    if run_dpo1:
        logging.info(f"\n{'='*20} Stage 2: DPO (Turn 1) {'='*20}")
        model = None
        tokenizer = None
        dpo1_trainer = None
        dpo1_train_dataset = None
        dpo1_eval_dataset = None
        current_model_path = args.output_sft_model_path

        try:
            if not os.path.exists(current_model_path):
                 logging.error(f"Input model for DPO Stage 1 not found at {current_model_path}. Previous stage might have failed or sync was incomplete.")
                 raise FileNotFoundError(f"Input model for DPO Stage 1 not found at {current_model_path}.")
            if not args.dpo1_train_dataset_path or not os.path.exists(args.dpo1_train_dataset_path):
                 raise FileNotFoundError(f"DPO1 dataset path not found: {args.dpo1_train_dataset_path}")

            logging.info(f"Processing DPO1 train dataset from: {args.dpo1_train_dataset_path}")
            tokenizer = AutoTokenizer.from_pretrained(current_model_path, trust_remote_code=True)
            logging.info(f"Loading tokenizer for DPO1 from: {current_model_path}")
            if tokenizer.pad_token is None:
                logging.warning("Tokenizer does not have a pad token. Setting pad_token = eos_token.")
                tokenizer.pad_token = tokenizer.eos_token
            if tokenizer.padding_side != 'left':
                 logging.info("Setting tokenizer padding_side to 'left' for DPOTrainer.")
                 tokenizer.padding_side = 'left'
            
            if getattr(tokenizer, 'apply_chat_template', None) is None:
                 logging.error("Tokenizer does not support `apply_chat_template` method, which is required by DPOTrainer when using a list of messages as 'prompt'. Please use a tokenizer that has a chat template defined.")
                 raise ValueError("Tokenizer missing chat template support needed for DPOTrainer with list prompts.")
            if getattr(tokenizer, 'chat_template', None) is None and getattr(tokenizer, 'default_chat_template', None) is None:
                 logging.warning("Tokenizer lacks a `chat_template` or `default_chat_template` attribute. DPOTrainer might default to a basic template if `apply_chat_template` still works, but formatting might be suboptimal.")
            
            dpo1_train_dataset = Dataset.from_generator(
                create_dpo1_generator,
                gen_kwargs={"file_path": args.dpo1_train_dataset_path, "tokenizer": tokenizer}
            )

            # max_steps = get_max_step(args.dpo1_train_dataset_path,accelerator.num_processes,args.per_device_train_batch_size,args.gradient_accumulation_steps,4)
            # logging.info(f"total training steps={max_steps}")

            dpo1_eval_dataset = Dataset.from_generator(
                create_dpo1_generator,
                gen_kwargs={"file_path": args.dpo1_eval_dataset_path, "tokenizer": tokenizer}
            )
            logging.info(f"Created DPO1 eval iterable dataset from: {args.dpo1_eval_dataset_path}")

            logging.info(f"Loading model for DPO Stage 1 from: {current_model_path}")
            model = AutoModelForCausalLM.from_pretrained(
                current_model_path,
                torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
                trust_remote_code=True,
                use_cache=False if args.gradient_checkpointing else True,
            )

            ref_model = AutoModelForCausalLM.from_pretrained(
                current_model_path,
                torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
                trust_remote_code=True,
                use_cache=False if args.gradient_checkpointing else True,
            )

            dpo1_training_args = DPOConfig(
                output_dir=args.output_dpo1_model_path,
                num_train_epochs=args.num_train_epochs_dpo,
                per_device_train_batch_size=args.per_device_train_batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                learning_rate=args.learning_rate_dpo,
                logging_steps=args.logging_steps,
                save_strategy=args.save_strategy,
                save_steps=args.save_steps if args.save_strategy == "steps" else None,
                save_total_limit=args.save_total_limit,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                eval_strategy=args.eval_strategy,
                eval_steps=args.eval_steps if args.eval_strategy == "steps" else None,
                lr_scheduler_type=args.lr_scheduler_type,
                warmup_ratio=args.warmup_ratio,
                bf16=args.bf16,
                fp16=args.fp16,
                gradient_checkpointing=args.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
                report_to=args.report_to,
                seed=args.seed,
                deepspeed=args.deepspeed_config,
                logging_first_step=True,
                beta=args.dpo_beta, 
                max_prompt_length=args.max_prompt_length,
                max_length=args.max_seq_length, 
                max_completion_length=args.max_completion_length, 
                load_best_model_at_end=args.load_best_model_at_end,
                dataset_num_proc=args.dataset_num_proc,
                # max_steps=max_steps
            )

            logging.info("Initializing DPO Trainer for Turn 1...")
            dpo1_trainer = DPOTrainer(
                model=model, 
                ref_model=ref_model,
                args=dpo1_training_args,
                train_dataset=dpo1_train_dataset,
                eval_dataset=dpo1_eval_dataset,
                processing_class=tokenizer,
            )

            logging.info("Starting DPO Stage 1 (Turn 1) training...")
            dpo1_trainer.train()
            logging.info("DPO Stage 1 (Turn 1) training finished.")
            
            dpo1_trainer.save_model(args.output_dpo1_model_path)
            logging.info(f"Saving DPO1 model and tokenizer to: {args.output_dpo1_model_path}")
            if accelerator.is_main_process:
                tokenizer.save_pretrained(args.output_dpo1_model_path)
                logging.info(f"Main process finished saving DPO1 model to {args.output_dpo1_model_path}")
            else:
                logging.info(f"Process {accelerator.process_index} is not main process, skipping direct save call.")

            logging.info("Waiting for all processes to finish DPO1 stage saving...")
            accelerator.wait_for_everyone()
            logging.info("All processes finished DPO1 stage.")

            current_model_path = args.output_dpo1_model_path
            logging.info(f"DPO1 stage complete. Model path for next stage: {current_model_path}")

        finally:
            del model
            del tokenizer
            del dpo1_trainer
            del dpo1_train_dataset
            del dpo1_eval_dataset 
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- DPO Stage 2 ---
    if run_dpo2:
        logging.info(f"\n{'='*20} Stage 3: DPO (Multi-Turn) {'='*20}")
        model = None
        tokenizer = None
        dpo2_trainer = None
        dpo2_train_dataset = None
        dpo2_eval_dataset = None
        current_model_path = args.output_dpo1_model_path

        try:
            if not os.path.exists(current_model_path):
                 logging.error(f"Input model for DPO Stage 2 not found at {current_model_path}. Previous stage might have failed or sync was incomplete.")
                 raise FileNotFoundError(f"Input model for DPO Stage 2 not found at {current_model_path}.")
            if not args.dpo2_train_dataset_path or not os.path.exists(args.dpo2_train_dataset_path):
                 raise FileNotFoundError(f"DPO2 dataset path not found: {args.dpo2_train_dataset_path}")

            tokenizer = AutoTokenizer.from_pretrained(current_model_path, trust_remote_code=True)
            if getattr(tokenizer, 'apply_chat_template', None) is None:
                 logging.error("Tokenizer does not support `apply_chat_template` method, required for DPOTrainer with list prompts.")
                 raise ValueError("Tokenizer missing chat template support needed for DPOTrainer with list prompts.")
            if getattr(tokenizer, 'chat_template', None) is None and getattr(tokenizer, 'default_chat_template', None) is None:
                 logging.warning("Tokenizer lacks a `chat_template` or `default_chat_template` attribute. Formatting might be suboptimal.")
            logging.info(f"Loading tokenizer for DPO2 from: {current_model_path}")
            if tokenizer.pad_token is None:
                logging.warning("Tokenizer does not have a pad token. Setting pad_token = eos_token.")
                tokenizer.pad_token = tokenizer.eos_token
            if tokenizer.padding_side != 'left':
                 logging.info("Setting tokenizer padding_side to 'left' for DPOTrainer.")
                 tokenizer.padding_side = 'left'

            logging.info(f"Creating DPO2 train iterable dataset from: {args.dpo2_train_dataset_path}")
            dpo2_train_dataset = Dataset.from_generator(
                create_dpo2_generator,
                gen_kwargs={"file_path": args.dpo2_train_dataset_path, "tokenizer": tokenizer} # Tokenizer passed for potential use or consistency, though DPO2 gen might not use it directly if DPOTrainer handles formatting
            )

            # max_steps = get_max_step(args.dpo2_train_dataset_path,accelerator.num_processes,args.per_device_train_batch_size,args.gradient_accumulation_steps,1)
            # logging.info(f"total training steps={max_steps}")

            logging.info(f"Creating DPO2 eval iterable dataset from: {args.dpo2_eval_dataset_path}")
            dpo2_eval_dataset = Dataset.from_generator(
                create_dpo2_generator,
                gen_kwargs={"file_path": args.dpo2_eval_dataset_path, "tokenizer": tokenizer}
            )

            logging.info(f"Loading model for DPO Stage 2 from: {current_model_path}")
            model = AutoModelForCausalLM.from_pretrained(
                current_model_path,
                torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
                trust_remote_code=True,
                use_cache=False if args.gradient_checkpointing else True,
            )

            ref_model = AutoModelForCausalLM.from_pretrained(
                current_model_path,
                torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
                trust_remote_code=True,
                use_cache=False if args.gradient_checkpointing else True,
            )


            dpo2_training_args = DPOConfig(
                output_dir=args.output_dpo2_model_path,
                num_train_epochs=args.num_train_epochs_dpo,
                per_device_train_batch_size=args.per_device_train_batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                learning_rate=args.learning_rate_dpo,
                logging_steps=args.logging_steps,
                save_strategy=args.save_strategy,
                save_steps=args.save_steps if args.save_strategy == "steps" else None,
                save_total_limit=args.save_total_limit,
                eval_strategy=args.eval_strategy,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                eval_steps=args.eval_steps if args.eval_strategy == "steps" else None,
                lr_scheduler_type=args.lr_scheduler_type,
                warmup_ratio=args.warmup_ratio,
                bf16=args.bf16,
                fp16=args.fp16,
                gradient_checkpointing=args.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
                report_to=args.report_to,
                remove_unused_columns=False, 
                seed=args.seed,
                deepspeed=args.deepspeed_config,
                logging_first_step=True,
                beta=args.dpo_beta, 
                max_prompt_length=args.max_prompt_length,
                max_length=args.max_seq_length, 
                max_completion_length=args.max_completion_length, 
                load_best_model_at_end=args.load_best_model_at_end,
                dataset_num_proc=args.dataset_num_proc,
                # max_steps=max_steps
            )

            logging.info("Initializing DPO Trainer for Multi-Turn...")
            dpo2_trainer = DPOTrainer(
                model=model,
                ref_model=ref_model,
                args=dpo2_training_args,
                train_dataset=dpo2_train_dataset,
                eval_dataset=dpo2_eval_dataset,
                processing_class=tokenizer,
            )

            logging.info("Starting DPO Stage 2 (Multi-Turn) training...")
            dpo2_trainer.train()
            logging.info("DPO Stage 2 (Multi-Turn) training finished.")

            logging.info(f"Saving final DPO2 model and tokenizer to: {args.output_dpo2_model_path}")
            dpo2_trainer.save_model(args.output_dpo2_model_path)
            if accelerator.is_main_process:
                tokenizer.save_pretrained(args.output_dpo2_model_path)
                logging.info(f"Main process finished saving final DPO2 model to {args.output_dpo2_model_path}")
            else:
                logging.info(f"Process {accelerator.process_index} is not main process, skipping direct save call.")

            logging.info("Waiting for all processes to finish DPO2 stage saving...")
            accelerator.wait_for_everyone()
            logging.info("All processes finished DPO2 stage.")

            logging.info(f"DPO2 stage complete. Final model saved to {args.output_dpo2_model_path}")

        finally:
            del model
            del tokenizer
            del dpo2_trainer
            del dpo2_train_dataset
            del dpo2_eval_dataset 
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not run_dpo1 and not run_dpo2:
         logging.info("No training stages were selected to run.")

    logging.info("--- Training Pipeline Finished ---")

if __name__ == "__main__":
    main()


