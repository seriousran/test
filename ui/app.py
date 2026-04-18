"""Streamlit planning UI — Nemotron-3-Super-120B Korean fine-tuning.

실행:
    streamlit run ui/app.py
"""
from __future__ import annotations

import sys
import pathlib

import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from compute.estimator import (
    GPUS,
    TrainPlan,
    estimate_training_time,
    estimate_vram,
    suggest_data_scale,
)

st.set_page_config(
    page_title="Nemotron-3-Super-120B · Korean FT Planner",
    page_icon=None,
    layout="wide",
)

st.title("Nemotron-3-Super-120B · 한국어 파인튜닝 플래너")
st.caption(
    "QLoRA SFT + DPO 를 위한 VRAM · 학습시간 · 비용 계산기. "
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B (120B total, 12B active MoE)."
)

# ---- Sidebar 입력 ----------------------------------------------------------
with st.sidebar:
    st.header("학습 구성")
    method = st.selectbox(
        "학습 방식",
        ["qlora", "lora_bf16", "full_zero3", "full_zero2"],
        index=0,
        help="QLoRA: 4-bit 동결 베이스 + LoRA 어댑터. 120B 규모에서 가장 현실적.",
    )

    gpu_key = st.selectbox(
        "GPU",
        list(GPUS.keys()),
        index=list(GPUS.keys()).index("RTX6000_Pro_96GB"),
        format_func=lambda k: f"{GPUS[k].name} ({GPUS[k].vram_gb:.0f}GB, {GPUS[k].interconnect})",
    )
    num_gpus = st.slider("GPU 개수", 1, 32, 2)

    st.divider()
    st.subheader("LoRA")
    lora_rank = st.select_slider("LoRA rank", options=[4, 8, 16, 32, 64, 128], value=16)
    lora_alpha = st.select_slider("LoRA alpha", options=[8, 16, 32, 64, 128, 256], value=32)
    lora_target_ratio = st.slider(
        "타겟 선형층 비율",
        0.02, 0.15, 0.06, 0.01,
        help="0.06 = q/k/v/o + gate/up/down 기본 설정",
    )

    st.divider()
    st.subheader("배치 / 시퀀스")
    seq_len = st.select_slider("Seq length", options=[1024, 2048, 4096, 8192, 16384, 32768], value=4096)
    micro_batch = st.slider("Micro batch (per-GPU)", 1, 8, 1)
    grad_accum = st.slider("Grad accumulation", 1, 64, 16)

    st.divider()
    st.subheader("옵티마이저")
    optimizer = st.selectbox(
        "Optimizer",
        ["paged_adamw_8bit", "adamw_8bit", "adafactor", "adamw_bf16"],
        index=0,
    )
    gradient_checkpointing = st.checkbox("Gradient checkpointing", value=True)
    flash_attention = st.checkbox("FlashAttention-2", value=True)

    st.divider()
    st.subheader("데이터")
    data_target = st.radio(
        "데이터 타입",
        ["reasoning_sft", "lang_dpo", "dapt"],
        format_func=lambda x: {
            "reasoning_sft": "한국어 Reasoning SFT",
            "lang_dpo": "언어 일관성 DPO",
            "dapt": "Domain-Adaptive 계속학습",
        }[x],
    )
    guide = suggest_data_scale(data_target)
    train_samples = st.number_input(
        "학습 샘플 수",
        min_value=1000,
        max_value=1_000_000_000,
        value=int(guide["recommended_samples"]),
        step=1000,
    )
    avg_tokens = st.number_input(
        "샘플당 평균 토큰",
        min_value=128,
        max_value=32768,
        value=int(guide["avg_tokens"]),
        step=128,
    )
    epochs = st.slider("Epochs", 0.25, 5.0, 2.0, 0.25)

plan = TrainPlan(
    method=method,
    base_precision="int4" if method == "qlora" else "bf16",
    adapter_precision="bf16",
    lora_rank=lora_rank,
    lora_alpha=lora_alpha,
    lora_target_ratio=lora_target_ratio,
    seq_len=seq_len,
    micro_batch=micro_batch,
    grad_accum=grad_accum,
    optimizer=optimizer,
    gradient_checkpointing=gradient_checkpointing,
    flash_attention=flash_attention,
    num_gpus=num_gpus,
    gpu_key=gpu_key,
    train_samples=int(train_samples),
    avg_tokens_per_sample=int(avg_tokens),
    epochs=epochs,
)

vram = estimate_vram(plan)
timing = estimate_training_time(plan)

# ---- 결과 ------------------------------------------------------------------
col1, col2, col3 = st.columns(3)
fit_icon = "FITS" if vram["fits"] else "OOM"
col1.metric("GPU당 메모리 사용", f"{vram['total_per_gpu_GB']:.1f} GB",
            f"한도 {vram['vram_per_gpu_GB']:.0f} GB · {fit_icon}")
col2.metric("학습 시간", f"{timing['training_hours']:.1f} h",
            f"≈ {timing['training_days']:.2f} 일")
col3.metric("예상 비용", f"${timing['est_cost_usd']:,.0f}",
            f"{plan.num_gpus}× {GPUS[plan.gpu_key].name}")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["VRAM 상세", "학습 시간", "데이터 가이드", "GPU 비교"])

with tab1:
    st.subheader("GPU 당 메모리 Breakdown")
    df = pd.DataFrame(
        {
            "항목": ["Base weights", "Gradients", "Optimizer state", "Activations"],
            "GB": [
                vram["base_weight_GB"],
                vram["gradient_GB"],
                vram["optimizer_state_GB"],
                vram["activation_GB"],
            ],
        }
    )
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.bar_chart(df.set_index("항목"))

    if not vram["fits"]:
        over_gb = vram["total_per_gpu_GB"] - vram["vram_per_gpu_GB"] * 0.92
        st.error(
            f"GPU 당 약 {over_gb:.1f}GB 초과. 다음 중 하나를 시도:\n"
            "- `num_gpus` 증가 (FSDP/ZeRO-3 샤딩)\n"
            "- `seq_len` 감소\n"
            "- `lora_rank` 감소\n"
            "- `paged_adamw_8bit` + gradient checkpointing 활성"
        )
    else:
        st.success(f"VRAM 여유: {vram['vram_per_gpu_GB'] * 0.92 - vram['total_per_gpu_GB']:.1f} GB / GPU")

with tab2:
    st.subheader("학습 시간 추정")
    st.write(
        pd.DataFrame(
            {
                "지표": [
                    "총 학습 토큰",
                    "학습 FLOPs (peta)",
                    "effective TFLOPs",
                    "MFU",
                    "Global batch",
                    "Steps / epoch",
                    "총 steps",
                ],
                "값": [
                    f"{timing['total_tokens_M']:.1f}M",
                    f"{timing['training_flops_P']:.1f}",
                    f"{timing['effective_tflops']:.1f}",
                    f"{timing['mfu']*100:.0f}%",
                    timing["global_batch"],
                    f"{timing['steps_per_epoch']:.0f}",
                    f"{timing['total_steps']:.0f}",
                ],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.info(
        "수치는 FLOPs/peak × MFU 기반 근사. 실제로 data loader, "
        "MoE routing imbalance, 체크포인트 저장 I/O 에서 10–30% 추가 오버헤드 가능."
    )

with tab3:
    st.subheader("데이터 규모 가이드")
    st.markdown(f"**{data_target}** — {guide['rationale']}")
    st.dataframe(
        pd.DataFrame(
            {
                "수준": ["최소 (신호 확인)", "권장", "강한 개선"],
                "샘플 수": [
                    f"{guide['min_samples']:,}",
                    f"{guide['recommended_samples']:,}",
                    f"{guide['strong_samples']:,}",
                ],
                "샘플당 토큰": [guide["avg_tokens"]] * 3,
                "총 토큰": [
                    f"{guide['min_samples'] * guide['avg_tokens'] / 1e6:.1f}M",
                    f"{guide['recommended_samples'] * guide['avg_tokens'] / 1e6:.1f}M",
                    f"{guide['strong_samples'] * guide['avg_tokens'] / 1e6:.1f}M",
                ],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("#### 한국어 파인튜닝 데이터 소스 참고")
    st.markdown(
        """
        - **Reasoning CoT 증류**: 교사 모델(GPT-4-class 또는 DeepSeek-R1) 로 수학·과학·코딩·논리 프롬프트에 한국어 CoT 생성
        - **Horangi 정합 도메인**: KMMLU, HAE-RAE, LogicKor, KoBEST, CLIcK, HRM8K
        - **언어 일관성 DPO**: 긴 한국어 프롬프트에 대한 (한국어 유지 응답, 외국어 드리프트 응답) 페어
        - **라이센스**: Nemotron 은 NVIDIA Open Model License — 상업 사용 가능하나 derivative 고지 필요
        """
    )

with tab4:
    st.subheader("GPU 간 비교 (동일 plan 기준)")
    rows = []
    for key, gpu in GPUS.items():
        p = TrainPlan(**{**plan.__dict__, "gpu_key": key})
        v = estimate_vram(p)
        t = estimate_training_time(p)
        rows.append(
            {
                "GPU": gpu.name,
                "VRAM": f"{gpu.vram_gb:.0f}GB",
                "NVLink/PCIe": gpu.interconnect,
                "GPU당 사용": f"{v['total_per_gpu_GB']:.1f}GB",
                "수용": "OK" if v["fits"] else "OOM",
                "학습 시간 (h)": f"{t['training_hours']:.1f}",
                f"{p.num_gpus}장 총비용 ($)": f"{t['est_cost_usd']:,.0f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("비용은 온디맨드 레퍼런스 가격 — 스팟 / 예약 시 30–70% 절감 가능.")

st.divider()
with st.expander("현재 plan YAML 보기 (학습 스크립트에 그대로 사용 가능)"):
    import yaml

    st.code(yaml.safe_dump(plan.__dict__, sort_keys=False, allow_unicode=True), language="yaml")
