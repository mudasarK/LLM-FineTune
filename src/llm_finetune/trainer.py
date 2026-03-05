from __future__ import annotations

from dataclasses import asdict
from typing import Optional

import torch
from transformers import Trainer as HfTrainer, TrainingArguments

from .config import TrainingConfig
from .data import load_and_prepare_datasets
from .strategies import load_base_model_and_tokenizer_for_strategy


class Trainer:
    """
    High-level orchestration for fine-tuning LLMs using different strategies.
    """

    def __init__(self, cfg: Optional[TrainingConfig] = None):
        self.cfg = cfg or TrainingConfig()

    def build_trainer(self) -> HfTrainer:
        cfg = self.cfg

        tokenized_ds, tokenizer = load_and_prepare_datasets(cfg.data, cfg.model)
        model, _ = load_base_model_and_tokenizer_for_strategy(cfg)

        train_dataset = tokenized_ds["train"]
        eval_dataset = tokenized_ds["test"] if "test" in tokenized_ds else None

        training_args = TrainingArguments(
            output_dir=cfg.output_dir,
            learning_rate=cfg.learning_rate,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.per_device_eval_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            num_train_epochs=cfg.num_train_epochs,
            max_steps=cfg.max_steps,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            logging_steps=cfg.logging_steps,
            evaluation_strategy="steps" if eval_dataset is not None else "no",
            eval_steps=cfg.eval_steps if eval_dataset is not None else None,
            save_steps=cfg.save_steps,
            save_total_limit=cfg.save_total_limit,
            fp16=cfg.fp16,
            bf16=cfg.bf16,
            gradient_checkpointing=cfg.gradient_checkpointing,
            report_to=[],
            seed=cfg.seed,
        )

        if tokenizer.pad_token is not None:
            model.config.pad_token_id = tokenizer.pad_token_id

        trainer = HfTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
        )

        return trainer

    def train(self) -> None:
        trainer = self.build_trainer()
        trainer.train()
        trainer.save_model(self.cfg.output_dir)

    def save_config(self) -> None:
        import json
        from pathlib import Path

        cfg_dict = self.cfg.to_dict()
        path = Path(self.cfg.output_dir) / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg_dict, indent=2))

