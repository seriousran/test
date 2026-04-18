"""언어 일관성 DPO — SFT 어댑터 위에서 rejected(외국어 드리프트) vs chosen(한국어 유지) 선호학습.

사용:
    accelerate launch --config_file train/configs/accelerate_fsdp.yaml \
        train/dpo_lang.py --config train/configs/dpo.yaml
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


@dataclass
class Config:
    model_name: str = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B"
    sft_adapter: str = "out/sft_qlora"
    train_file: str = "data/out/lang_dpo.curated.jsonl"
    output_dir: str = "out/dpo"
    # DPO
    beta: float = 0.1
    loss_type: str = "sigmoid"           # or "ipo", "kto_pair"
    max_length: int = 4096
    max_prompt_length: int = 1024
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 5e-6
    num_train_epochs: float = 1.0
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 3
    report_to: str = "wandb"
    run_name: str = "nemotron3-120b-ko-dpo"
    seed: int = 42
    # LoRA (새 DPO 어댑터)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "w1", "w2", "w3",
    ])


def load_config(path: Path) -> Config:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(**raw)


def build_models(cfg: Config):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tok = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
        device_map={"": torch.cuda.current_device()},
    )
    base.config.use_cache = False

    # SFT 어댑터를 머지하지 않고 로드하여 정책 모델로 사용.
    # TRL DPOTrainer 가 ref model 을 어댑터 disable 로 자동 처리.
    policy = PeftModel.from_pretrained(base, cfg.sft_adapter, is_trainable=True)
    return policy, tok


def to_dpo_row(ex: dict, tok) -> dict:
    prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
    return {"prompt": prompt, "chosen": ex["chosen"], "rejected": ex["rejected"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(args.config)

    policy, tok = build_models(cfg)

    ds = load_dataset("json", data_files=cfg.train_file, split="train")
    ds = ds.map(lambda x: to_dpo_row(x, tok), remove_columns=ds.column_names)

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dpo_args = DPOConfig(
        output_dir=cfg.output_dir,
        beta=cfg.beta,
        loss_type=cfg.loss_type,
        max_length=cfg.max_length,
        max_prompt_length=cfg.max_prompt_length,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        optim=cfg.optim,
        gradient_checkpointing=cfg.gradient_checkpointing,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=cfg.report_to,
        run_name=cfg.run_name,
        seed=cfg.seed,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=policy,
        ref_model=None,           # peft adapter disable 로 ref 대체
        args=dpo_args,
        train_dataset=ds,
        tokenizer=tok,
        peft_config=lora,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tok.save_pretrained(cfg.output_dir)


if __name__ == "__main__":
    main()
