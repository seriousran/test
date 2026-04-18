"""QLoRA SFT for Nemotron-3-Super-120B-A12B.

- 4-bit NF4 quantized base (bitsandbytes)
- LoRA adapters on attention + MoE expert linear layers
- TRL SFTTrainer, FlashAttention-2
- Optional FSDP for multi-GPU (accelerate launch with FSDP config)

사용:
    accelerate launch --config_file train/configs/accelerate_fsdp.yaml \
        train/sft_qlora.py --config train/configs/sft_qlora.yaml
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


@dataclass
class Config:
    model_name: str = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B"
    train_file: str = "data/out/ko_cot.curated.jsonl"
    eval_file: str | None = None
    output_dir: str = "out/sft_qlora"
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        # Nemotron-3-Super MoE expert linears
        "w1", "w2", "w3",
    ])
    # Training
    seq_len: int = 4096
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    num_train_epochs: float = 2.0
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.0
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 3
    report_to: str = "wandb"
    run_name: str = "nemotron3-120b-ko-sft"
    seed: int = 42
    # 4-bit
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    use_double_quant: bool = True


def load_config(path: Path) -> Config:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(**raw)


def build_model_and_tokenizer(cfg: Config):
    compute_dtype = getattr(torch, cfg.bnb_4bit_compute_dtype)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.use_double_quant,
    )

    tok = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb,
        torch_dtype=compute_dtype,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
        device_map={"": torch.cuda.current_device()},
    )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg.gradient_checkpointing
    )
    return model, tok


def format_example(ex: dict, tok) -> dict:
    """TRL SFTTrainer 에 chat-style messages 그대로 전달."""
    return {"text": tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)

    model, tok = build_model_and_tokenizer(cfg)

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    ds_train = load_dataset("json", data_files=cfg.train_file, split="train")
    ds_train = ds_train.map(lambda x: format_example(x, tok), remove_columns=ds_train.column_names)
    ds_eval = None
    if cfg.eval_file:
        ds_eval = load_dataset("json", data_files=cfg.eval_file, split="train")
        ds_eval = ds_eval.map(lambda x: format_example(x, tok), remove_columns=ds_eval.column_names)

    training_args = SFTConfig(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        weight_decay=cfg.weight_decay,
        optim=cfg.optim,
        gradient_checkpointing=cfg.gradient_checkpointing,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=cfg.report_to,
        run_name=cfg.run_name,
        seed=cfg.seed,
        max_seq_length=cfg.seq_len,
        packing=False,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
        peft_config=lora,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)


if __name__ == "__main__":
    main()
