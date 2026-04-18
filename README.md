# Nemotron-3-Super-120B Korean Optimization

QLoRA SFT + DPO 파이프라인 for **nvidia/NVIDIA-Nemotron-3-Super-120B-A12B** (120B total / 12B active MoE).

## 목표
1. **한국어 reasoning(추론) 모드 품질** 향상 — Horangi 리더보드 기준
2. **롱컨텍스트/롱제너레이션 언어 드리프트 완화** — 한국어 유지율 향상

## 접근
- **QLoRA SFT**: 한국어 CoT (Chain-of-Thought) 데이터로 reasoning trace 강화
- **DPO**: 언어 일관성 페어 (한국어 유지 vs. 드리프트된 외국어 혼입) 로 선호학습
- 실질적으로 2×RTX 6000 Pro Blackwell / 2×H100 에서 학습 가능

## 레포 구조
```
compute/estimator.py       VRAM·학습시간·비용 계산 엔진
ui/app.py                  Streamlit 플래닝 UI
data/gen_reasoning.py      교사 모델로 한국어 CoT 증류
data/gen_lang_consistency.py  롱컨텍스트 드리프트 DPO 페어
data/curate.py             dedup / 품질 필터 / 길이 버켓
train/sft_qlora.py         QLoRA SFT 런너 (TRL)
train/dpo_lang.py          언어 일관성 DPO 런너
train/configs/             hyperparam YAML
eval/horangi_runner.py     Horangi 벤치 runner
eval/lang_drift_probe.py   긴 생성 한국어 유지율 측정
```

## 빠른 시작
```bash
pip install -r requirements.txt

# 1) 계획 UI 실행 (GPU·데이터·시간 산정)
streamlit run ui/app.py

# 2) 데이터 생성 (교사 모델 필요 — vLLM 엔드포인트)
python data/gen_reasoning.py --teacher-url http://localhost:8000 --out data/out/ko_cot.jsonl --n 30000
python data/gen_lang_consistency.py --base-url http://localhost:8000 --out data/out/lang_dpo.jsonl --n 20000
python data/curate.py --in data/out/ --out data/out/curated/

# 3) QLoRA SFT
accelerate launch train/sft_qlora.py --config train/configs/sft_qlora.yaml

# 4) DPO (SFT 어댑터 위에서)
accelerate launch train/dpo_lang.py --config train/configs/dpo.yaml

# 5) 평가
python eval/horangi_runner.py --adapter out/dpo
python eval/lang_drift_probe.py --adapter out/dpo
```

## 컴퓨팅 현실 가이드 (120B / 12B-active)

| 방식 | 필요 VRAM | 2×RTX 6000 Ada 48GB | 2×RTX 6000 Pro 96GB | 2×H100 80GB |
|---|---|---|---|---|
| BF16 추론 | ~240GB | ❌ | ❌ | ❌ (4장 필요) |
| NVFP4 추론 | ~60GB | ✅ | ✅ | ✅ |
| **QLoRA SFT** (NF4 base + LoRA r=16) | ~70–90GB | ⚠️ offload | ✅ **권장** | ✅ |
| LoRA (BF16 base) | ~260GB | ❌ | ❌ | ❌ |
| Full FT (ZeRO-3) | ~2TB+ | ❌ | ❌ | ❌ |

정확한 수치는 `streamlit run ui/app.py` 로 계산하세요.
