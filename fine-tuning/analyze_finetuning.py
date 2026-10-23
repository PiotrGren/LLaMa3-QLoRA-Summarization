import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from evaluate import load as load_metric
from functools import partial
from datasets import load_dataset

# Ścieżki do plików
trainer_state_path = './peft-meta-llama-3/checkpoint-2000/trainer_state.json'
model_dir = './peft-meta-llama-3/final_peft_model'
base_model_name = 'meta-llama/Meta-Llama-3-8B'
plots_output_dir = './results/visualizations'
output_dir = './results'
metrics_output_dir = './results/metrics'
os.makedirs(output_dir, exist_ok=True)

# Wczytanie danych
with open(trainer_state_path, 'r') as f:
    trainer_state = json.load(f)
log_history = pd.DataFrame(trainer_state['log_history'])

# Wczytanie zbioru testowego
dataset_name = "abisee/cnn_dailymail"
dataset_version = "2.0.0"
dataset = load_dataset(dataset_name, dataset_version)
test_dataset = dataset['test']

# Tworzenie wykresów dla strat i metryk ewaluacji

def plot_training_logs(log_history, output_dir):
    plt.figure(figsize=(10, 6))
    
    # Strata
    plt.plot(log_history['step'], log_history['loss'], label='Training Loss', color='blue', alpha=0.6)
    
    # Strata ewaluacji
    eval_logs = log_history.dropna(subset=['eval_loss'])
    
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.title('Training Loss Over Steps')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'training_loss_plot.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(eval_logs['step'], eval_logs['eval_loss'], label='Evaluation Loss', color='red', alpha=0.8)
    plt.xlabel('Training Step')
    plt.ylabel('Loss')
    plt.title('Evaluation Loss Over Steps')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'evaluation_loss_plot.png'))
    plt.close()

# Wykres harmonogramu tempa uczenia
def plot_learning_rate(log_history, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(log_history['step'], log_history['learning_rate'], label='Learning Rate', color='purple', alpha=0.7)
    plt.xlabel('Training Step')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule Over Steps')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'learning_rate_schedule.png'))
    plt.close()

# Wykres norm gradientów
def plot_grad_norms(log_history, output_dir):
    plt.figure(figsize=(10, 6))
    grad_logs = log_history.dropna(subset=['grad_norm'])
    plt.plot(grad_logs['step'], grad_logs['grad_norm'], label='Gradient Norm', color='green', alpha=0.7)
    plt.xlabel('Training Step')
    plt.ylabel('Gradient Norm')
    plt.title('Gradient Norms Over Steps')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'gradient_norms.png'))
    plt.close()

# Straty w skali logarytmicznej
def plot_loss_log_scale(log_history, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(log_history['step'], log_history['loss'], label='Training Loss', color='blue', alpha=0.6)
    eval_logs = log_history.dropna(subset=['eval_loss'])
    
    plt.yscale('log')
    plt.xlabel('Training Step')
    plt.ylabel('Loss (Log Scale)')
    plt.title('Training and Evaluation Loss (Log Scale)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'training_loss_log_scale.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(eval_logs['step'], eval_logs['eval_loss'], label='Evaluation Loss', color='red', alpha=0.8)
    plt.yscale('log')
    plt.xlabel('Training Steps')
    plt.ylabel('Loss (Log Scale)')
    plt.title('Evaluation Loss (Log Scale)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'evaluation_loss_log_scale.png'))
    plt.close()

plot_training_logs(log_history, plots_output_dir)
plot_learning_rate(log_history, plots_output_dir)
plot_grad_norms(log_history, plots_output_dir)
plot_loss_log_scale(log_history, plots_output_dir)

# Generowanie promptów zgodnie z formatem trenowania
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
    return formatted_prompt

# Porównanie odpowiedzi modeli
def compare_models(base_model_name, fine_tuned_model_dir, tokenizer, output_dir, test_dataset):
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
    fine_tuned_model = AutoModelForCausalLM.from_pretrained(fine_tuned_model_dir)

    sampled_data = test_dataset.shuffle(seed=42).select(range(2))  # Losowanie 2 przykładów
    results = []
    
    for sample in sampled_data:
        prompt = create_prompt(sample)
        base_response = tokenizer.decode(
            base_model.generate(tokenizer(prompt, return_tensors='pt').input_ids.to(base_model.device), max_new_tokens=50)[0],
            skip_special_tokens=True
        )
        fine_tuned_response = tokenizer.decode(
            fine_tuned_model.generate(tokenizer(prompt, return_tensors='pt').input_ids.to(fine_tuned_model.device), max_new_tokens=50)[0],
            skip_special_tokens=True
        )
        results.append(f"""
### INSTRUCTION:
{prompt}

### BASE MODEL:
{base_response}

### FINE-TUNED PEFT MODEL:
{fine_tuned_response}
""")
    
    with open(os.path.join(output_dir, 'model_comparison.txt'), 'w') as f:
        f.write('\n\n'.join(results))

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
compare_models(base_model_name, model_dir, tokenizer, output_dir, test_dataset)

# Normalizacja strat
def normalize_loss(log_history):
    max_loss = log_history[['loss', 'eval_loss']].max().max()
    log_history['normalized_loss'] = log_history['loss'] / max_loss
    log_history['normalized_eval_loss'] = log_history['eval_loss'] / max_loss
    return log_history

log_history = normalize_loss(log_history)

# Wykres znormalizowanych strat
def plot_normalized_losses(log_history, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(log_history['step'], log_history['normalized_loss'], label='Training Loss (Normalized)', color='blue', alpha=0.6)
    plt.plot(log_history['step'], log_history['normalized_eval_loss'], label='Evaluation Loss (Normalized)', color='red', alpha=0.8)
    plt.xlabel('Training Step')
    plt.ylabel('Normalized Loss')
    plt.title('Normalized Training and Evaluation Loss Over Steps')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'normalized_loss_comparison.png'))
    plt.close()

plot_normalized_losses(log_history, plots_output_dir)

# Generowanie promptów zgodnie z formatem trenowania
def create_prompt(sample):
    INTRO_BLURB = "Below is an instruction that describes a task. Write a response that appropriately completes the request."
    INSTRUCTION_KEY = "### Instruct: Summarize the article below."
    RESPONSE_KEY = "### Output:"
    END_KEY = "### End"

    blurb = f'\n{INTRO_BLURB}'
    instruction = f"{INSTRUCTION_KEY}"
    input_context = f"{sample['article']}" if sample['article'] else None
    response = f"{RESPONSE_KEY}\n{sample['highlights']}"
    end = f"{END_KEY}"

    parts = [part for part in [blurb, instruction, input_context, response, end] if part]

    formatted_prompt = "\n\n".join(parts)
    return formatted_prompt

# Metryki BLEU i ROUGE
rouge = load_metric('rouge')
bleu = load_metric('bleu')

def compute_metrics_for_batches(model_dir, tokenizer, test_dataset, batch_size, rouge, bleu):
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    sampled_data = test_dataset.shuffle(seed=42).select(range(batch_size * 2))  # 2 batche

    batch_metrics = []
    for i in range(2):
        batch_data = sampled_data.select(range(i * batch_size, (i + 1) * batch_size))
        batch_rouge, batch_bleu = [], []
        for sample in batch_data:
            prompt = create_prompt(sample)
            reference = sample['highlights']
            output = tokenizer.decode(
                model.generate(tokenizer(prompt, return_tensors='pt').input_ids.to(model.device), max_new_tokens=100)[0],
                skip_special_tokens=True
            )
            rouge_result = rouge.compute(predictions=[output], references=[reference])
            bleu_result = bleu.compute(predictions=[output], references=[[reference]])
            batch_rouge.append(rouge_result)
            batch_bleu.append(bleu_result)
        batch_metrics.append({
            'rouge': batch_rouge,
            'bleu': batch_bleu
        })
    return batch_metrics

# Obliczenie wyników dla modelu bazowego i dostrojonego
base_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
fine_tuned_tokenizer = AutoTokenizer.from_pretrained(model_dir)

base_metrics = compute_metrics_for_batches(base_model_name, base_tokenizer, test_dataset, 50, rouge, bleu)
fine_tuned_metrics = compute_metrics_for_batches(model_dir, fine_tuned_tokenizer, test_dataset, 50, rouge, bleu)

# Zapis wyników do pliku
metrics_file_path = os.path.join(metrics_output_dir, 'detailed_metrics_comparison.txt')
with open(metrics_file_path, 'w') as f:
    for i, (base, fine) in enumerate(zip(base_metrics, fine_tuned_metrics)):
        f.write(f"Batch {i + 1} Base Model:\n")
        for j, (rouge, bleu) in enumerate(zip(base['rouge'], base['bleu'])):
            f.write(f"  Example {j + 1}: ROUGE: {rouge}, BLEU: {bleu}\n")
        f.write(f"Batch {i + 1} Fine-Tuned Model:\n")
        for j, (rouge, bleu) in enumerate(zip(fine['rouge'], fine['bleu'])):
            f.write(f"  Example {j + 1}: ROUGE: {rouge}, BLEU: {bleu}\n")

# Histogramy wyników
def plot_histograms(base_metrics, fine_tuned_metrics, output_dir):
    base_rouge = [r['rouge1'].mid.fmeasure for batch in base_metrics for r in batch['rouge']]
    fine_rouge = [r['rouge1'].mid.fmeasure for batch in fine_tuned_metrics for r in batch['rouge']]
    base_bleu = [b['bleu'] for batch in base_metrics for b in batch['bleu']]
    fine_bleu = [b['bleu'] for batch in fine_tuned_metrics for b in batch['bleu']]

    plt.figure(figsize=(10, 6))
    plt.hist([base_rouge, fine_rouge], label=['Base Model', 'Fine-Tuned Model'], bins=20, alpha=0.7)
    plt.xlabel('ROUGE-1 F1 Score')
    plt.ylabel('Frequency')
    plt.title('ROUGE-1 Comparison')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'rouge_histogram.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist([base_bleu, fine_bleu], label=['Base Model', 'Fine-Tuned Model'], bins=20, alpha=0.7)
    plt.xlabel('BLEU Score')
    plt.ylabel('Frequency')
    plt.title('BLEU Comparison')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'bleu_histogram.png'))
    plt.close()

plot_histograms(base_metrics, fine_tuned_metrics, plots_output_dir)