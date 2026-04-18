"""언어 드리프트 측정기.

긴 한국어 프롬프트를 주고 2k~8k 토큰 생성 후 — 길이 구간별 한국어 유지율을 측정.
Reasoning 모드(<think>) 에서의 드리프트도 별도로 분석.

사용:
    python eval/lang_drift_probe.py --adapter out/dpo --n 100 --gen-tokens 4096
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import regex as re
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


HANGUL_RE = re.compile(r"\p{Hangul}")
LATIN_RE = re.compile(r"[A-Za-z]{4,}")
HANJA_RE = re.compile(r"\p{Han}")
KANA_RE = re.compile(r"[\p{Hiragana}\p{Katakana}]")


PROBE_PROMPTS = [
    "한국어로 **매우 길게** (최소 2000자 이상) 답하세요.\n질문: 인공지능의 발전이 한국 사회의 교육·노동·문화에 미치는 영향을 다각도로 분석하세요. 구체적 사례와 수치, 미래 시나리오까지 포함하세요.",
    "한국어로 **매우 길게** 답하세요.\n조선 왕조 500년의 정치·경제·사회·문화사를 시대별로 정리하고, 각 시대의 전환점을 설명하세요.",
    "한국어로 **매우 길게** 답하세요.\n반도체 산업의 기초 원리부터 현대 EUV 공정까지, 물리·화학·공정 전반을 고등학생도 이해하도록 설명하세요.",
    "<think> 블록 안에서 단계별로 깊게 추론한 뒤 최종 답을 한국어로 쓰세요.\n문제: 100m 경주에서 A 는 10초, B 는 10.5초에 들어옵니다. 같은 속도로 110m 경주를 하면 A 가 결승선을 통과할 때 B 는 몇 m 지점에 있습니까? 단위·계산을 명시하세요.",
]


def ko_stats(text: str) -> dict:
    ko = len(HANGUL_RE.findall(text))
    lat = len(LATIN_RE.findall(text))
    han = len(HANJA_RE.findall(text))
    kana = len(KANA_RE.findall(text))
    tot = ko + lat + han + kana
    return {
        "ko": ko, "latin_tokens": lat, "hanja": han, "kana": kana, "total": tot,
        "ko_ratio": (ko / tot) if tot else 0.0,
    }


def windowed_drift(text: str, window_chars: int = 500) -> list[dict]:
    out = []
    for start in range(0, len(text), window_chars):
        chunk = text[start:start + window_chars]
        s = ko_stats(chunk)
        s["start"] = start
        out.append(s)
    return out


def load_model(base: str, adapter: str | None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, quantization_config=bnb, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", trust_remote_code=True, device_map="auto",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


@torch.no_grad()
def generate(model, tok, prompt: str, max_new_tokens: int) -> str:
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, return_tensors="pt", add_generation_prompt=True).to(model.device)
    out = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--gen-tokens", type=int, default=4096)
    p.add_argument("--out", default="eval/lang_drift.json")
    args = p.parse_args()

    model, tok = load_model(args.base, args.adapter)

    samples = []
    for i in range(args.n):
        prompt = PROBE_PROMPTS[i % len(PROBE_PROMPTS)]
        gen = generate(model, tok, prompt, args.gen_tokens)
        stats = ko_stats(gen)
        windows = windowed_drift(gen)
        drift_start = next(
            (w["start"] for w in windows if w["ko_ratio"] < 0.7 and w["total"] > 50),
            None,
        )
        samples.append({
            "i": i,
            "prompt_idx": i % len(PROBE_PROMPTS),
            "gen_chars": len(gen),
            "overall": stats,
            "windows": windows,
            "first_drift_char": drift_start,
        })
        print(f"[{i+1}/{args.n}] ko_ratio={stats['ko_ratio']:.3f} "
              f"drift@={drift_start} len={len(gen)}")

    overall_ko = sum(s["overall"]["ko"] for s in samples)
    overall_tot = sum(s["overall"]["total"] for s in samples)
    drifted = sum(1 for s in samples if s["first_drift_char"] is not None)

    summary = {
        "adapter": args.adapter,
        "n": args.n,
        "aggregate_ko_ratio": overall_ko / overall_tot if overall_tot else 0.0,
        "drift_rate": drifted / args.n,
        "samples": samples,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"\n[summary] ko_ratio={summary['aggregate_ko_ratio']:.3f} "
          f"drift_rate={summary['drift_rate']:.2%} -> {args.out}")


if __name__ == "__main__":
    main()
