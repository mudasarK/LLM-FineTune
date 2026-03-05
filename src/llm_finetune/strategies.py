from __future__ import annotations

from typing import Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig as PeftLoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from .config import TrainingConfig, TrainingStrategy


def _get_dtype(dtype_str: str | None):
    if dtype_str is None:
        return None
    dtype_str = dtype_str.lower()
    if dtype_str in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if dtype_str in {"float16", "fp16"}:
        return torch.float16
    if dtype_str in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch_dtype: {dtype_str}")


def load_base_model_and_tokenizer_for_strategy(
    cfg: TrainingConfig,
) -> Tuple[torch.nn.Module, TrainingStrategy]:
    """
    Load a base model configured for the requested strategy.

    - full: standard fp16/bf16 model
    - lora: standard precision model + LoRA adapters
    - qlora: 4-bit quantized model + LoRA adapters
    """
    strategy = cfg.strategy
    model_id = cfg.model.model_id

    torch_dtype = _get_dtype(cfg.model.torch_dtype) or (
        torch.bfloat16 if cfg.bf16 else (torch.float16 if cfg.fp16 else None)
    )

    if strategy == "qlora":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if cfg.bf16 else torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map="auto",
        )

    if strategy in {"lora", "qlora"}:
        lora_cfg = cfg.lora
        peft_cfg = PeftLoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.lora_alpha,
            lora_dropout=lora_cfg.lora_dropout,
            target_modules=lora_cfg.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)

    return model, strategy

