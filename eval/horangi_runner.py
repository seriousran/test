"""Horangi 리더보드 정합 태스크 러너 (경량 버전).

Horangi 원 리더보드는 자체 러너/LM-Eval 등과 통합되어 있으나, 여기서는
파인튜닝 반복 중 빠르게 회귀 체크를 할 수 있는 서브셋 평가자를 제공한다.

포함 태스크:
- KMMLU (샘플링)
- HAE-RAE Bench
- LogicKor (자체 채점 — judge 모델 필요)
- KoBEST SentiNeg

사용:
    python eval/horangi_runner.py --adapter out/dpo --tasks kmmlu,haerae,kobest
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


TASKS = {
    "kmmlu": {"dataset": "HAERAE-HUB/KMMLU", "split": "test", "subset": "Korean-History"},
    "haerae": {"dataset": "HAERAE-HUB/HAE_RAE_BENCH_1.1", "split": "test", "subset": None},
    "kobest_sentineg": {"dataset": "skt/kobest_v1", "split": "test", "subset": "sentineg"},
}


def load_model(base_name: str, adapter: str | None, four_bit: bool = True):
    bnb = None
    if four_bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    tok = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_name,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
        device_map="auto",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


@torch.no_grad()
def score_multichoice(model, tok, prompt: str, choices: list[str]) -> int:
    """Choice 별 logP 비교로 답 선택."""
    scores = []
    for c in choices:
        full = prompt + c
        ids = tok(full, return_tensors="pt").input_ids.to(model.device)
        out = model(ids, labels=ids)
        scores.append(-out.loss.item() * ids.shape[1])
    return int(torch.tensor(scores).argmax().item())


def run_kmmlu(model, tok, n: int = 200) -> dict:
    ds = load_dataset("HAERAE-HUB/KMMLU", "Korean-History", split="test")
    ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
    correct = 0
    for ex in ds:
        prompt = f"질문: {ex['question']}\n"
        for i, opt in enumerate([ex["A"], ex["B"], ex["C"], ex["D"]]):
            prompt += f"{chr(65+i)}. {opt}\n"
        prompt += "정답: "
        pred = score_multichoice(model, tok, prompt, ["A", "B", "C", "D"])
        gold = "ABCD".index(ex["answer"])
        correct += int(pred == gold)
    return {"task": "kmmlu_korean_history", "n": len(ds), "acc": correct / len(ds)}


def run_haerae(model, tok, n: int = 200) -> dict:
    ds = load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.1", split="test")
    ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
    correct = 0
    for ex in ds:
        opts = [ex[k] for k in ("A", "B", "C", "D", "E") if k in ex and ex[k]]
        prompt = ex["query"] + "\n"
        for i, o in enumerate(opts):
            prompt += f"{chr(65+i)}. {o}\n"
        prompt += "정답: "
        pred = score_multichoice(model, tok, prompt, [chr(65+i) for i in range(len(opts))])
        gold = ord(ex["answer"]) - ord("A")
        correct += int(pred == gold)
    return {"task": "haerae", "n": len(ds), "acc": correct / len(ds)}


def run_kobest_sentineg(model, tok, n: int = 200) -> dict:
    ds = load_dataset("skt/kobest_v1", "sentineg", split="test")
    ds = ds.shuffle(seed=0).select(range(min(n, len(ds))))
    correct = 0
    for ex in ds:
        prompt = f"문장: {ex['sentence']}\n감정(긍정/부정): "
        pred = score_multichoice(model, tok, prompt, ["긍정", "부정"])
        # label: 1=긍정, 0=부정
        gold = 0 if ex["label"] == 1 else 1
        correct += int(pred == gold)
    return {"task": "kobest_sentineg", "n": len(ds), "acc": correct / len(ds)}


RUNNERS = {
    "kmmlu": run_kmmlu,
    "haerae": run_haerae,
    "kobest_sentineg": run_kobest_sentineg,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--tasks", default="kmmlu,haerae,kobest_sentineg")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--out", default="eval/results.json")
    args = p.parse_args()

    model, tok = load_model(args.base, args.adapter)
    results = []
    for t in args.tasks.split(","):
        t = t.strip()
        if t not in RUNNERS:
            print(f"[skip] unknown task: {t}")
            continue
        print(f"[run] {t}")
        r = RUNNERS[t](model, tok, args.n)
        print(f"[{t}] acc={r['acc']:.4f}")
        results.append(r)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"adapter": args.adapter, "results": results}, fh, ensure_ascii=False, indent=2)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
