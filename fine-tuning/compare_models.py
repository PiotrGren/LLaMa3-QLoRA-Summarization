import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from evaluate import load as load_metric
from functools import partial
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    HfArgumentParser,
    TrainingArguments,
    Trainer,
    GenerationConfig,
    set_seed
)
import torch

compute_dtype = getattr(torch, 'bfloat16' if torch.cuda.get_device_properties(0).major >= 8 else 'float16')
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=False,
)

# Ścieżki do plików
trainer_state_path = './peft-meta-llama-3/checkpoint-2000/trainer_state.json'
model_dir = './peft-meta-llama-3/final_peft_model'
base_model_name = 'meta-llama/Meta-Llama-3-8B'
plots_output_dir = './results/visualizations'
output_dir = './results'
metrics_output_dir = './results/metrics'
os.makedirs(output_dir, exist_ok=True)

dataset_name = "abisee/cnn_dailymail"
dataset_version = "2.0.0"
dataset = load_dataset(dataset_name, dataset_version)
test_dataset = dataset['test']


def create_prompt(sample):
    INTRO_BLURB = "Below is an instruction that descirbes a task. Write a response that appropriately completes the request."
    INSTRUCTION_KEY = "### Instruct: Summarize the article below."
    
    blurb = f'\n{INTRO_BLURB}'
    instruction = f"{INSTRUCTION_KEY}"
    input_context = f"{sample['article']}" if sample['article'] else None
    
    parts = [part for part in [blurb, instruction, input_context]]
    
    formatted_prompt = "\n\n".join(parts)
    return formatted_prompt

device_map = {"":0}

def create_prompt_for_base_model(sample):
    INTRO_BLURB = "Summarize the article below."
    blurb = f'\n{INTRO_BLURB}'
    input_context = f"{sample['article']}" if sample['article'] else None

    parts = [part for part in [blurb, input_context]]
    formatted_prompt = "\n\n".join(parts)
    return formatted_prompt


def compare_models(base_model_name, fine_tuned_model_dir, tokenizer, output_dir, test_dataset, device_map):
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, device_map = device_map, quantization_config=bnb_config)
    fine_tuned_model = AutoModelForCausalLM.from_pretrained(fine_tuned_model_dir, device_map = device_map)

    sampled_data = test_dataset.shuffle(seed=123).select(range(5))  # Losowanie 2 przykładów
    results = []
    
    for sample in sampled_data:
        prompt1 = create_prompt(sample)
        prompt2 = create_prompt_for_base_model(sample)
        input_ids1 = tokenizer(prompt1, return_tensors='pt', padding=True, truncation=True, return_attention_mask=True)
        input_ids2 = tokenizer(prompt2, return_tensors='pt', padding=True, truncation=True, return_attention_mask=True)
        base_response = tokenizer.decode(
            base_model.generate(input_ids2.input_ids.to(base_model.device),attention_mask=input_ids2.attention_mask.to(base_model.device), max_new_tokens=150)[0],
            skip_special_tokens=True
        )
        fine_tuned_response = tokenizer.decode(
            fine_tuned_model.generate(input_ids1.input_ids.to(fine_tuned_model.device), attention_mask=input_ids1.attention_mask.to(fine_tuned_model.device), max_new_tokens=150)[0],
            skip_special_tokens=True
        )
        results.append(f"""
### INSTRUCTION:
{prompt1}

### HIGHLIGHT:
{sample['highlights']}

### BASE MODEL:
{base_response}

### FINE-TUNED PEFT MODEL:
{fine_tuned_response}
""")
    
    with open(os.path.join(output_dir, 'model_comparison.txt'), 'w') as f:
        f.write('\n\n'.join(results))

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token
compare_models(base_model_name, model_dir, tokenizer, output_dir, test_dataset, device_map)
