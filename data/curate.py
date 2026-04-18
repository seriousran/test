"""합성 데이터 큐레이션: 중복 제거, 품질 필터, 길이 버켓.

사용 예:
    python data/curate.py --in data/out/ko_cot.jsonl --out data/out/ko_cot.curated.jsonl --min-ko-ratio 0.85
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import regex as re


HANGUL_RE = re.compile(r"\p{Hangul}")
LATIN_RE = re.compile(r"[A-Za-z]{4,}")


def ko_ratio(t: str) -> float:
    ko = len(HANGUL_RE.findall(t))
    en = len(LATIN_RE.findall(t))
    tot = ko + en
    return ko / tot if tot else 0.0


def msg_text(ex: dict) -> str:
    if "messages" in ex:
        return "\n".join(m["content"] for m in ex["messages"])
    return json.dumps(ex, ensure_ascii=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-ko-ratio", type=float, default=0.80)
    p.add_argument("--min-chars", type=int, default=80)
    p.add_argument("--max-chars", type=int, default=20_000)
    a = p.parse_args()

    seen: set[str] = set()
    kept = dropped_dup = dropped_qual = 0

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.inp.open("r", encoding="utf-8") as fin, a.out.open("w", encoding="utf-8") as fout:
        for line in fin:
            try:
                ex = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = msg_text(ex)
            # dedup — 최초 512자 해시
            h = hashlib.md5(text[:512].encode("utf-8")).hexdigest()
            if h in seen:
                dropped_dup += 1
                continue
            seen.add(h)

            if not (a.min_chars <= len(text) <= a.max_chars):
                dropped_qual += 1
                continue
            if ko_ratio(text) < a.min_ko_ratio and "rejected" not in ex:
                dropped_qual += 1
                continue

            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[curate] kept={kept} dup={dropped_dup} qual={dropped_qual} -> {a.out}")


if __name__ == "__main__":
    main()
