# Llama 3 8B: QLoRA Fine-Tuning for News Summarisation

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Transformers">
  <img src="https://img.shields.io/badge/PEFT%20%28QLoRA%29-FF9D00?logo=huggingface&logoColor=black" alt="PEFT (QLoRA)">
  <img src="https://img.shields.io/badge/bitsandbytes-5C5C5C" alt="bitsandbytes">
  <img src="https://img.shields.io/badge/TRL-FFB000" alt="TRL">
  <img src="https://img.shields.io/badge/NVIDIA%20A100-76B900?logo=nvidia&logoColor=white" alt="NVIDIA A100">
</p>

Code and results from my B.Sc. Eng. thesis, *Fine-Tuning Large Language Models* (original title in Polish: *Proces dostrajania (Fine-Tuning) dużych modeli językowych*). Rzeszów University of Technology, Data Engineering & Analysis, 2025, defence grade 5.0/5.0.

The thesis covers parameter-efficient fine-tuning (PEFT) of large language models in theory and in practice:
- **Theory:** LoRA, QLoRA (4-bit NormalFloat, double quantisation) and other PEFT methods.
- **Practice:** **Meta Llama 3 8B** fine-tuned for abstractive news summarisation on **CNN/DailyMail**, using a single **NVIDIA A100 40 GB** GPU of the university compute cluster.

## Setup

| | |
|---|---|
| Base model | `meta-llama/Meta-Llama-3-8B` |
| Method | QLoRA: 4-bit NF4 quantisation (bitsandbytes) + LoRA adapters (PEFT) |
| LoRA | r = 16, alpha = 16, dropout = 0.05, attention projections |
| Data | `abisee/cnn_dailymail` 2.0.0, instruction-style prompts |
| Training | 2,000 steps, batch size 1 × gradient accumulation 4, lr 2e-4, `paged_adamw_8bit`, max length 2,048 tokens |
| Hardware | 1 × NVIDIA A100 40 GB, ~39 GB peak memory, ~99.7% mean GPU utilisation (custom NVML monitor) |
| Stack | PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Datasets, Evaluate |

## Results

Base vs. fine-tuned model on 2 random batches of 50 CNN/DailyMail test articles each. Values are mean scores:

| Batch | Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU |
|---|---|---|---|---|---|
| 1 | Base | 0.1344 | 0.1320 | 0.1344 | 0.0677 |
| 1 | **Fine-tuned** | **0.1491** | **0.1465** | **0.1491** | **0.0770** |
| 2 | Base | 0.1394 | 0.1371 | 0.1394 | 0.0717 |
| 2 | **Fine-tuned** | **0.1554** | **0.1529** | **0.1554** | **0.0817** |

- Fine-tuning improved ROUGE-1 by about **11%** and BLEU by about **14%** (relative) on both batches.
- Validation loss decreased from 1.888 (step 50) to 1.854 (step 2,000).
- Absolute scores are low because generated summaries were much longer than the reference highlights (high length ratio). The run covered under 3% of one epoch, a deliberate budget on a shared cluster.
- Natural next steps:
  - stronger length control (stop criteria / `max_new_tokens`);
  - longer training;
  - LoRA on MLP layers as well. Note: `dense` in the adapter config has no matching module in Llama 3, so only the q/k/v projections were adapted.

Plots are in `fine-tuning/results/visualizations/`: loss curves, learning-rate schedule, gradient norms, ROUGE/BLEU histograms and an interactive 3D loss surface. GPU telemetry is in `fine-tuning/results/gpumonitor/`. Example summaries are in `fine-tuning/results/model_comparison.txt`.

## Repository structure

```
fine-tuning/
├── finetuning.py              # QLoRA training (4-bit base model + LoRA, HF Trainer, GPU monitor)
├── compare_models.py          # generation + ROUGE/BLEU evaluation: base vs. fine-tuned
├── analyze_finetuning.py      # training-log analysis and plots
├── analyze_gpumonitor.py      # GPU telemetry analysis
├── analyze.ipynb, local_analysis.ipynb
├── utilities/                 # NVML-based GPU monitor, helpers
├── trainer_state.json         # full training log (2,000 steps)
├── peft-meta-llama-3/final_peft_model/adapter_config.json
├── gpumonitor_data/           # raw GPU telemetry from the training run
└── results/                   # metrics, comparisons, visualisations
docs/
├── BSc_thesis_Gren_PL.pdf                 # full thesis (Polish)
├── BSc_defence_slides_Gren_PL.pdf         # defence presentation (Polish)
└── summarisation_comparison_examples_PL.pdf
```

The trained adapter weights and intermediate checkpoints are not included because of their size.

## Running

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118   # match your CUDA version
pip install -r requirements.txt
huggingface-cli login            # access to meta-llama/Meta-Llama-3-8B is gated

cd fine-tuning
python finetuning.py             # writes checkpoints to ./peft-meta-llama-3/
python compare_models.py         # base vs. fine-tuned evaluation -> ./results/
python analyze_finetuning.py     # training plots -> ./results/visualizations/
```

A CUDA GPU with about 40 GB of memory is required for the configuration above.

## Author

**Piotr Greń**. Thesis supervisor: dr inż. Marcin Kowalik. Computations were run on the Rzeszów University of Technology GPU cluster.

Built with Meta Llama 3.
