"""한국어 Reasoning CoT 합성 스크립트.

교사 모델(OpenAI-호환 엔드포인트)에 한국어 추론 문제를 주고,
`<think>...</think>` 스타일의 CoT 와 최종 답을 생성해 JSONL 로 저장한다.

사용 예:
    python data/gen_reasoning.py \
        --teacher-url http://localhost:8000/v1 \
        --teacher-model deepseek-r1 \
        --seed-file data/seeds/reasoning_seeds_ko.jsonl \
        --out data/out/ko_cot.jsonl \
        --n 30000 \
        --concurrency 16
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
from tqdm.asyncio import tqdm_asyncio


DOMAINS = [
    "수학 (중등/고등/경시)",
    "과학 (물리·화학·생물)",
    "코딩 (Python/알고리즘)",
    "논리 퍼즐 / 추론",
    "한국어 상식 (역사·지리·문화)",
    "법률·경제 상식",
    "독해·논증 분석",
]

SYSTEM_TEACHER = """당신은 한국어로만 사고하고 답하는 추론 교사입니다.
규칙:
1) 반드시 한국어로만 작성하세요. 외국어·로마자·한자 혼용은 변수명·고유명사 외에는 금지입니다.
2) <think> ... </think> 블록에 단계별 사고를 쓰고, 그 뒤에 최종 답을 간결히 제시하세요.
3) 사고 과정에서 자기검증(self-check)을 최소 1회 수행하세요.
4) 수학·코드에는 공식/수식을 정확히 쓰고, 답은 반드시 근거를 따져 쓰세요.
"""

PROMPT_FACTORY = """[도메인] {domain}
[난이도] {difficulty}

위 도메인·난이도에 맞는 **새로운** 문제를 하나 만들고, 그 문제에 대해 당신이 직접 풀이하세요.
출력 형식(JSON):
{{
  "problem": "...문제...",
  "think": "<think>단계별 사고</think>",
  "answer": "최종 답"
}}
"""

DIFFICULTIES = ["초급", "중급", "상급", "경시/전문가"]


@dataclass
class Args:
    teacher_url: str
    teacher_model: str
    out: Path
    n: int
    concurrency: int
    api_key: str
    seed: int
    max_tokens: int
    temperature: float


async def call_teacher(client: httpx.AsyncClient, args: Args, prompt: str) -> dict | None:
    payload = {
        "model": args.teacher_model,
        "messages": [
            {"role": "system", "content": SYSTEM_TEACHER},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    try:
        r = await client.post(
            f"{args.teacher_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=120.0,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        obj = json.loads(content)
        if not all(k in obj for k in ("problem", "think", "answer")):
            return None
        return obj
    except Exception as e:
        print(f"[warn] teacher call failed: {e}", file=sys.stderr)
        return None


def to_training_example(raw: dict) -> dict:
    """SFT chat format — Nemotron 의 reasoning 토큰 스타일."""
    return {
        "messages": [
            {"role": "system", "content": "당신은 한국어로 단계적으로 사고하는 유용한 AI 입니다."},
            {"role": "user", "content": raw["problem"]},
            {"role": "assistant", "content": f"{raw['think']}\n\n{raw['answer']}"},
        ],
        "meta": {"source": "synthetic_cot_ko"},
    }


async def worker(args: Args, client: httpx.AsyncClient, sem: asyncio.Semaphore,
                 rng: random.Random, fh) -> dict | None:
    async with sem:
        prompt = PROMPT_FACTORY.format(
            domain=rng.choice(DOMAINS),
            difficulty=rng.choice(DIFFICULTIES),
        )
        raw = await call_teacher(client, args, prompt)
        if raw is None:
            return None
        ex = to_training_example(raw)
        fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        fh.flush()
        return ex


async def main_async(args: Args) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient() as client, args.out.open("w", encoding="utf-8") as fh:
        tasks = [worker(args, client, sem, rng, fh) for _ in range(args.n)]
        results = await tqdm_asyncio.gather(*tasks, desc="generating")

    ok = sum(1 for r in results if r is not None)
    print(f"[done] wrote {ok}/{args.n} examples to {args.out}")


def parse() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-url", required=True, help="OpenAI-호환 v1 엔드포인트")
    p.add_argument("--teacher-model", default="deepseek-r1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=30_000)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--api-key", default=os.environ.get("TEACHER_API_KEY", ""))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()
    return Args(**vars(a))


if __name__ == "__main__":
    asyncio.run(main_async(parse()))
