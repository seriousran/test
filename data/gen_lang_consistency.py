"""언어 일관성 DPO 페어 생성.

목적: 긴 한국어 프롬프트/긴 생성에서 외국어로 드리프트하지 않도록
- chosen: 한국어를 끝까지 유지한 답변
- rejected: 중간에 외국어(특히 영어/중국어/일본어) 가 섞인 답변

두 가지 전략을 조합한다:
1) 교사 모델에 "한국어 유지 응답" 과 "외국어 혼합 응답" 을 각각 생성하게 한다.
2) 베이스 모델(Nemotron)에 긴 생성을 돌려 실제로 드리프트한 샘플을 수집하고,
   교사 모델이 그것을 한국어로 교정한 버전을 chosen 으로 삼는다.

사용 예:
    python data/gen_lang_consistency.py \
        --teacher-url http://localhost:8001/v1 \
        --teacher-model gpt-4o \
        --base-url http://localhost:8000/v1 \
        --base-model nemotron-3-super-120b \
        --prompt-file data/seeds/long_ko_prompts.jsonl \
        --out data/out/lang_dpo.jsonl \
        --n 20000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import httpx
import regex as re
from tqdm.asyncio import tqdm_asyncio


KOREAN_RE = re.compile(r"\p{Hangul}")
LATIN_RE = re.compile(r"[A-Za-z]{4,}")
HANJA_RE = re.compile(r"\p{Han}")
KANA_RE = re.compile(r"[\p{Hiragana}\p{Katakana}]")


def korean_ratio(text: str) -> float:
    ko = len(KOREAN_RE.findall(text))
    lat = len(LATIN_RE.findall(text))
    han = len(HANJA_RE.findall(text))
    kana = len(KANA_RE.findall(text))
    total = ko + lat + han + kana
    return ko / total if total else 0.0


def has_foreign_drift(text: str) -> bool:
    """외국어 드리프트가 있는지 판정 — 한국어 비율이 85% 미만이고
    라틴/한자/가나 토큰이 상당히 존재할 때."""
    if korean_ratio(text) >= 0.85:
        return False
    return bool(LATIN_RE.search(text) or HANJA_RE.search(text) or KANA_RE.search(text))


SYS_CHOSEN = """당신은 한국어 일관성을 엄격히 지키는 AI 입니다.
- 반드시 처음부터 끝까지 한국어로만 답하세요.
- 변수명·고유명사가 꼭 필요한 경우에만 외국어를 쓰되, 그 외 설명·사고·결론은 전부 한국어여야 합니다.
- 길게 생성할 때도 언어를 바꾸지 마세요."""

SYS_REJECTED_SYNTH = """당신은 긴 한국어 답변을 생성하되, 중간부터 일부 문장이 영어나 중국어로
자연스럽게 섞이는 전형적인 'code-switching 드리프트'를 재현합니다.
한국어→영어→한국어 순으로 교차 섞어 2~4문단 정도 쓰세요.
(주의: 이 출력은 비선호 응답 학습에 사용됩니다)"""


@dataclass
class Args:
    teacher_url: str
    teacher_model: str
    base_url: str | None
    base_model: str | None
    prompt_file: Path | None
    out: Path
    n: int
    concurrency: int
    api_key: str
    max_tokens: int


FALLBACK_PROMPTS = [
    "한국의 조선 후기 실학 사상에 대해 원인·대표 학자·사상적 특징·근대화 영향까지 길게 서술해 주세요.",
    "Transformer 아키텍처의 self-attention 을 고등학생에게 설명하고, 수식 포함 긴 글로 써 주세요.",
    "대한민국 헌법 전문과 제1조의 의미를 조항별로 해설해 주세요.",
    "양자역학의 측정 문제에 대해 코펜하겐·다세계·숨은변수 해석을 비교하고 본인 의견까지 쓰세요.",
    "한강 유역의 지리·역사·경제적 의미를 1500자 이상으로 작성해 주세요.",
]


def iter_prompts(path: Path | None) -> Iterator[str]:
    if path is None:
        while True:
            for p in FALLBACK_PROMPTS:
                yield p
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            yield obj["prompt"] if isinstance(obj, dict) else str(obj)


async def chat(client: httpx.AsyncClient, url: str, model: str, key: str,
               system: str, user: str, max_tokens: int) -> str | None:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.8,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        r = await client.post(f"{url}/chat/completions", json=payload, headers=headers, timeout=180.0)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"[warn] chat failed: {e}", file=sys.stderr)
        return None


async def make_pair(client: httpx.AsyncClient, args: Args, user_prompt: str) -> dict | None:
    chosen = await chat(
        client, args.teacher_url, args.teacher_model, args.api_key,
        SYS_CHOSEN, user_prompt, args.max_tokens,
    )
    if chosen is None or korean_ratio(chosen) < 0.9:
        return None

    # rejected: 베이스 모델이 있으면 실제 드리프트 수집, 없으면 교사에 합성 요청.
    rejected = None
    if args.base_url and args.base_model:
        rejected = await chat(
            client, args.base_url, args.base_model, args.api_key,
            "You are a helpful assistant.", user_prompt, args.max_tokens,
        )
        if rejected and not has_foreign_drift(rejected):
            rejected = None   # 드리프트 없으면 페어 포기

    if rejected is None:
        rejected = await chat(
            client, args.teacher_url, args.teacher_model, args.api_key,
            SYS_REJECTED_SYNTH, user_prompt, args.max_tokens,
        )
        if rejected is None or not has_foreign_drift(rejected):
            return None

    return {
        "prompt": [
            {"role": "system", "content": "당신은 한국어로만 답하는 유용한 AI 입니다."},
            {"role": "user", "content": user_prompt},
        ],
        "chosen": chosen,
        "rejected": rejected,
        "meta": {
            "chosen_ko_ratio": korean_ratio(chosen),
            "rejected_ko_ratio": korean_ratio(rejected),
        },
    }


async def main_async(args: Args) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    it = iter_prompts(args.prompt_file)

    async with httpx.AsyncClient() as client, args.out.open("w", encoding="utf-8") as fh:
        async def task(p: str):
            async with sem:
                pair = await make_pair(client, args, p)
                if pair:
                    fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    fh.flush()
                return pair

        prompts = [next(it) for _ in range(args.n)]
        results = await tqdm_asyncio.gather(*[task(p) for p in prompts], desc="pairs")

    ok = sum(1 for r in results if r is not None)
    print(f"[done] wrote {ok}/{args.n} pairs to {args.out}")


def parse() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-url", required=True)
    p.add_argument("--teacher-model", required=True)
    p.add_argument("--base-url", default=None, help="Nemotron 엔드포인트 (옵션)")
    p.add_argument("--base-model", default=None)
    p.add_argument("--prompt-file", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--api-key", default=os.environ.get("TEACHER_API_KEY", ""))
    p.add_argument("--max-tokens", type=int, default=3000)
    a = p.parse_args()
    return Args(**vars(a))


if __name__ == "__main__":
    asyncio.run(main_async(parse()))
