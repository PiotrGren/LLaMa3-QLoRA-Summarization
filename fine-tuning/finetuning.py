import os
import torch
import transformers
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
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from huggingface_hub import interpreter_login
from accelerate import infer_auto_device_map, init_empty_weights
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd
import numpy as np
import evaluate
import time
from functools import partial
from utilities.utilities import printout, gen, print_trainable_parameters, GPUMonitor

dash_line = '-'.join('' for x in range(100))
line = f'{dash_line}'

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Narzędzie do monitorowania GPU
print("Initializing GPUMonitor instance")
print(line)
monitor = GPUMonitor()


# Załadowanie zbioru danych
print(line)
print("Loading dataset...")
print(line)

dataset_name = "abisee/cnn_dailymail"
dataset_version = "2.0.0"   # To tylko do tego zbioru danych bo ma jakieś 3 wersje
dataset = load_dataset(dataset_name, dataset_version)
print(f"{dataset}\n\n")
dataset['train'][0]


# Konfiguracja precyzji oraz kwantyzacji modelu
print(line)
print("Initializing BitsAndBytes configuration (model quantization)...")
print(line)

compute_dtype = getattr(torch, 'bfloat16' if torch.cuda.get_device_properties(0).major >= 8 else 'float16')
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=False,
)


# Załadowanie modelu
print(line)
print('Loading Meta Llama 3 [8B] model and compatible tokenizer...')
print(line)

model_name = "meta-llama/Meta-Llama-3-8B"
torch.cuda.empty_cache()
device_map = {"":0} # infer_auto_device_map(base_model, no_split_module_classes=["LlamaDecoderLayer"]) # {"": 0}

with init_empty_weights():
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        quantization_config=bnb_config,
        trust_remote_code=True,
        use_auth_token=True,
        #force_download=True
    )
base_model.tie_weights()
#device_map = infer_auto_device_map(base_model, no_split_module_classes=["LlamaDecoderLayer"])

print(base_model.device)
print(base_model)
#base_model = base_model.to('cuda')




tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    padding_side="left",
    add_eos_token=True,
    add_bos_token=True,
    use_fast=False
)
tokenizer.pad_token = tokenizer.eos_token


# Przetwarzanie zbioru danych
def create_prompt(sample):
    INTRO_BLURB = "Below is an instruction that descirbes a task. Write a response that appropriately completes the request."
    INSTRUCTION_KEY = "### Instruct: Summarize the article below."
    RESPONSE_KEY = "### Output:"
    END_KEY = "### End"
    
    blurb = f'\n{INTRO_BLURB}'
    instruction = f"{INSTRUCTION_KEY}"
    input_context = f"{sample['article']}" if sample['article'] else None
    response = f"{RESPONSE_KEY}\n{sample['highlights']}"
    end = f"{END_KEY}"
    
    parts = [part for part in [blurb, instruction, input_context, response, end]]
    
    formatted_prompt = "\n\n".join(parts)
    sample['prompt'] = formatted_prompt
    
    return sample


def get_max_length(model):
    conf = model.config
    max_length = None
    
    for length_setting in ["n_positions", "max_position_embeddings", "seq_length"]:
        max_length = getattr(model.config, length_setting, None)
        
        if max_length:
            print(f'Found max length: {max_length}')
            break
        
    if not max_length or max_length > 4096:
        max_length = 2048
        print(f"Using default max length: {max_length}")
        
    return max_length


def preprocess_batch(batch, tokenizer, max_length):
    processed_batch = tokenizer(
        batch['prompt'],
        max_length=max_length,
        truncation=True,
        padding='max_length',
        return_tensors='pt'
    )
    
    for key in processed_batch:
        processed_batch[key] = processed_batch[key].to("cuda:0")
    return processed_batch


def preprocess_dataset(tokenizer: AutoTokenizer, max_length: int, seed, dataset):
    '''
    Formatowanie oraz tokenizacja zbioru danych. Zbiór danych będzie gotowy do trenowania modelu.
    '''
    line = '-'.join('' for x in range(100))
    
    print(line)
    print('PREPROCESSING DATASET...')
    print(line)
    
    dataset = dataset.map(create_prompt) #batched=True) # - opcjonalnie
    
    _preprocessing_function = partial(preprocess_batch, max_length=max_length, tokenizer=tokenizer)
    dataset = dataset.map(
        _preprocessing_function,
        batched=True,
        remove_columns=['id', 'article', 'highlights']
    )
    
    # dataset = dataset.filter(lambda sample: len(sample['input_ids']) < max_length)
    
    dataset = dataset.shuffle(seed=seed)
    
    return dataset

seed = 169783
max_length = get_max_length(base_model)

train_dataset = preprocess_dataset(tokenizer, max_length, seed, dataset['train'])
eval_dataset = preprocess_dataset(tokenizer, max_length, seed, dataset['validation'])

print(train_dataset)
print(eval_dataset)

# Konfiguracja LoRA i przygotowanie modelu z jej pomocą
print(line)
print('Configuration of LoRA technique and preparation of the model for training...')
print(line)

prepared_model = prepare_model_for_kbit_training(base_model)


lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'dense'],
    bias="none",
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

prepared_model.gradient_checkpointing_enable()

peft_model = get_peft_model(prepared_model, lora_config)

print(print_trainable_parameters(peft_model))
print("\n")
for name, param in peft_model.named_parameters():
    print(f"{name}: {param.device}")


# Przygotowanie procesu dostrajania
print(line)
print('Configuration of the learning process parameters and preparation of the trainer...')
print(line)

output_dir = f'./peft-meta-llama-3'

peft_training_args = TrainingArguments(
    output_dir=output_dir,
    warmup_steps=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    max_steps=2000,
    learning_rate=2e-4,
    optim='paged_adamw_8bit',
    logging_steps=25,
    logging_dir="./logs",
    save_strategy='steps',
    save_steps=100,
    eval_strategy='steps',
    eval_steps=50,
    do_eval=True,
    gradient_checkpointing=True,
    report_to='none',
    overwrite_output_dir=True,
    group_by_length=True,
)

peft_model.config.use_cache = False

eval_dataset = eval_dataset.select(range(600))

peft_trainer = Trainer(
    model=peft_model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=peft_training_args,
    data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
)


# Proces dostrajania modelu
print(line)
print('Fine-Tuning...')
print(line)

num_gpus = 1 #torch.cuda.device_count()

monitor.start(output_folder='./gpumonitor_data', num_gpus=num_gpus)

peft_trainer.train()

monitor.stop()


# Zapis wytrenowanego modelu
model_dir = os.path.join(output_dir, 'final_peft_model')
peft_model.save_pretrained(model_dir)
tokenizer.save_pretrained(model_dir)

print(f'Model saved in: {model_dir}')


print(line)
print('Fine-Tuning process completed succesfully!')
print(line)
