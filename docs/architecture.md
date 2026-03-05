## Architecture

This mini-project is structured like a small production library so that:

- **Training logic** is isolated from configuration and data loading
- **Strategies** (full, LoRA, QLoRA) are pluggable
- **CLI and notebooks** are thin layers on top of the core package

### Modules

- `config.py`
  - Dataclasses for `ModelConfig`, `DataConfig`, `LoraConfig`, and `TrainingConfig`
  - Central place to define hyperparameters and strategy selection

- `data.py`
  - `load_tokenizer` – builds a tokenizer for the selected base model
  - `load_and_prepare_datasets` – loads a Hugging Face dataset and tokenizes it for causal LM fine-tuning

- `strategies.py`
  - `load_base_model_and_tokenizer_for_strategy` – loads a base model configured for:
    - **full** – standard fp16/bf16 model
    - **lora** – adds LoRA adapters on top
    - **qlora** – 4-bit quantized model + LoRA
  - Uses `peft` + `bitsandbytes` where appropriate

- `trainer.py`
  - `Trainer` class:
    - Builds datasets, tokenizer, and model from a `TrainingConfig`
    - Creates a `transformers.Trainer` with `TrainingArguments`
    - Handles training and saving the final model and config

- `cli.py`
  - Argument parsing
  - Instantiates `TrainingConfig` from the command line
  - Runs training via the `Trainer` class

### Extensibility

- Add new strategies by:
  - Extending `TrainingStrategy` in `config.py`
  - Implementing the behavior in `strategies.py`
- Add new datasets or tasks by:
  - Extending `DataConfig`
  - Adjusting `load_and_prepare_datasets` or adding new loader helpers

