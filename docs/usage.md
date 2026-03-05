## Usage

This document explains how to run fine-tuning using the CLI and how to adapt configurations.

### 1. Environment setup

```bash
cd LLM-FineTune
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

You will need:

- A recent GPU with sufficient VRAM
- CUDA drivers compatible with your PyTorch/`bitsandbytes` setup

### 2. Basic CLI runs

#### LoRA fine-tune example

```bash
python -m llm_finetune.cli \
  --model_id meta-llama/Meta-Llama-3-8B-Instruct \
  --dataset imdb \
  --strategy lora \
  --output_dir outputs/llama3-imdb-lora \
  --num_train_epochs 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --bf16
```

#### QLoRA fine-tune example

```bash
python -m llm_finetune.cli \
  --model_id meta-llama/Meta-Llama-3-8B-Instruct \
  --dataset imdb \
  --strategy qlora \
  --output_dir outputs/llama3-imdb-qlora \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --bf16
```

#### Full fine-tune example

```bash
python -m llm_finetune.cli \
  --model_id meta-llama/Meta-Llama-3-8B-Instruct \
  --dataset imdb \
  --strategy full \
  --output_dir outputs/llama3-imdb-full \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --bf16
```

> ⚠️ **Full fine-tuning** is very memory intensive and generally not recommended unless you have enough GPU capacity.

### 3. Customizing configs in Python

In Python (e.g. from a notebook or script):

```python
from llm_finetune import TrainingConfig, Trainer

cfg = TrainingConfig()
cfg.model.model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
cfg.data.dataset_name = "imdb"
cfg.strategy = "lora"
cfg.output_dir = "outputs/llama3-imdb-lora"

trainer = Trainer(cfg)
trainer.save_config()
trainer.train()
```

### 4. Notebook workflow

- Launch Jupyter:

```bash
jupyter notebook notebooks/01_lora_qlora_finetune.ipynb
```

- The notebook shows:
  - How to build `TrainingConfig` objects
  - How to trigger training runs interactively
  - How to inspect/save generated models

