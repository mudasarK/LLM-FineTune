# LLM-FineTune

Modular, production-style templates for fine-tuning large language models (LLMs) using modern open-source libraries.

The project focuses on **three training strategies**:

- **Full fine-tuning** – update all model weights
- **LoRA** – parameter-efficient fine-tuning using low-rank adapters
- **QLoRA** – 4-bit quantization + LoRA for training larger models on limited GPUs

Everything is structured as a small Python package so you can:

- Reuse the code across experiments and projects
- Run training from the command line
- Drive the same code from Jupyter notebooks

## Layout

- `requirements.txt` – Python dependencies
- `src/llm_finetune/`
  - `config.py` – dataclasses and helpers for training/configuration
  - `data.py` – dataset loading and tokenization
  - `strategies.py` – implementations of full, LoRA, and QLoRA strategies
  - `trainer.py` – high-level training orchestration
  - `cli.py` – command-line entrypoint (train/eval)
- `notebooks/`
  - `01_lora_qlora_finetune.ipynb` – end-to-end example using the package
- `docs/`
  - `architecture.md` – overview of modules and responsibilities
  - `usage.md` – how to configure and run training/evaluation

## Quickstart

### 1. Install

Create a virtual environment and install dependencies:

```bash
cd LLM-FineTune
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Minimal example (CLI)

```bash
python -m llm_finetune.cli \
  --model_id meta-llama/Meta-Llama-3-8B-Instruct \
  --dataset imdb \
  --strategy lora \
  --output_dir outputs/llama3-imdb-lora
```

This will:

- Download the base model and tokenizer
- Load the dataset via `datasets`
- Apply the selected fine-tuning strategy
- Train and save the resulting model/checkpoints to `output_dir`

### 3. Jupyter workflow

Open the notebook:

```bash
jupyter notebook notebooks/01_lora_qlora_finetune.ipynb
```

The notebook:

- Shows how to define configs in Python
- Reuses `llm_finetune` modules (`config`, `data`, `trainer`)
- Demonstrates LoRA/QLoRA runs in an interactive workflow

## Notes

- The code assumes **GPU availability** for meaningful training (especially QLoRA).
- QLoRA requires `bitsandbytes` and a supported CUDA environment.
- The defaults are conservative; adjust batch size, learning rate, and max steps to your hardware and dataset.

