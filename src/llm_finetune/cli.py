from __future__ import annotations

import argparse

from .config import TrainingConfig, ModelConfig, DataConfig
from .trainer import Trainer


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description="LLM fine-tuning CLI (full, LoRA, QLoRA).")

    parser.add_argument("--model_id", type=str, required=True, help="Base model ID from Hugging Face Hub.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name for `datasets.load_dataset`.")
    parser.add_argument(
        "--strategy",
        type=str,
        default="lora",
        choices=["full", "lora", "qlora"],
        help="Fine-tuning strategy.",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/run", help="Output directory for checkpoints.")

    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=-1)

    parser.add_argument("--bf16", action="store_true", help="Use bfloat16.")
    parser.add_argument("--fp16", action="store_true", help="Use float16.")

    args = parser.parse_args()

    model_cfg = ModelConfig(model_id=args.model_id)
    data_cfg = DataConfig(dataset_name=args.dataset, max_length=args.max_length)

    train_cfg = TrainingConfig(
        output_dir=args.output_dir,
        strategy=args.strategy,  # type: ignore[arg-type]
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        bf16=args.bf16,
        fp16=args.fp16,
        model=model_cfg,
        data=data_cfg,
    )

    return train_cfg


def main() -> None:
    cfg = parse_args()
    trainer = Trainer(cfg)
    trainer.save_config()
    trainer.train()


if __name__ == "__main__":
    main()

