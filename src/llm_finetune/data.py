from __future__ import annotations

from dataclasses import asdict
from typing import Tuple, Dict, Any

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .config import DataConfig, ModelConfig


def load_tokenizer(model_cfg: ModelConfig) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_and_prepare_datasets(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
) -> Tuple[DatasetDict, PreTrainedTokenizerBase]:
    """
    Load a dataset using `datasets` and tokenize it for causal LM fine-tuning.
    """
    tokenizer = load_tokenizer(model_cfg)

    raw = load_dataset(data_cfg.dataset_name)

    text_col = data_cfg.text_column

    def tokenize_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch[text_col],
            max_length=data_cfg.max_length,
            padding=data_cfg.padding,
            truncation=data_cfg.truncation,
        )

    num_proc = data_cfg.num_proc
    tokenized = raw.map(
        tokenize_fn,
        batched=True,
        num_proc=num_proc,
        desc=f"Tokenizing dataset {data_cfg.dataset_name} with {asdict(data_cfg)}",
    )

    # Causal LM expects labels to be input_ids shifted; Trainer can handle that
    # if labels are present. We simply copy input_ids.
    tokenized = tokenized.map(
        lambda batch: {"labels": batch["input_ids"]},
        batched=True,
        num_proc=num_proc,
        desc="Copying input_ids to labels",
    )

    return tokenized, tokenizer

