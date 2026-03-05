from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Literal, Dict, Any


@dataclass
class ModelConfig:
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    load_in_4bit: bool = False
    torch_dtype: Optional[str] = None  # e.g. "bfloat16" or "float16"


@dataclass
class DataConfig:
    dataset_name: str = "imdb"
    text_column: str = "text"
    label_column: Optional[str] = "label"
    max_length: int = 512
    padding: Literal["max_length", "longest"] = "max_length"
    truncation: bool = True
    num_proc: Optional[int] = None


@dataclass
class LoraConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Optional[list[str]] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


TrainingStrategy = Literal["full", "lora", "qlora"]


@dataclass
class TrainingConfig:
    output_dir: str = "outputs/run"
    strategy: TrainingStrategy = "lora"

    # core training hyperparameters
    learning_rate: float = 2e-4
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 3

    # misc
    seed: int = 42
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.__dict__,
            "data": self.data.__dict__,
            "lora": self.lora.__dict__,
            "training": {k: v for k, v in self.__dict__.items() if k not in {"model", "data", "lora"}},
        }

