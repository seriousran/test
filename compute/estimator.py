"""VRAM / training-time / cost estimator for Nemotron-3-Super-120B-A12B fine-tuning.

수식은 대략적인 근사이며 구현 세부사항(activation-checkpointing, FlashAttention,
MoE routing overhead, grad accumulation 등)에 따라 ±20% 편차가 있을 수 있다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal

# ---- 모델 상수 (Nemotron-3-Super-120B-A12B) ------------------------------
TOTAL_PARAMS = 120e9          # total
ACTIVE_PARAMS = 12e9          # per-token activated (MoE)
HIDDEN_SIZE = 8192            # 추정치 (공개된 범위)
NUM_LAYERS = 64               # hybrid Mamba-2 + Attn + MoE
VOCAB_SIZE = 256_000

# bytes / param
BYTES = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "nvfp4": 0.5,
    "int4": 0.5,   # QLoRA NF4
    "int8": 1.0,
}

# ---- GPU 카탈로그 ----------------------------------------------------------
@dataclass(frozen=True)
class GPU:
    name: str
    vram_gb: float
    bf16_tflops: float   # dense BF16
    fp8_tflops: float    # dense FP8 / NVFP4 (sparsity 미적용)
    hourly_usd: float    # 레퍼런스 클라우드 가격 (온디맨드 기준 대략)
    interconnect: str    # "NVLink" / "PCIe"

GPUS: dict[str, GPU] = {
    "H100_80GB_SXM":      GPU("H100 80GB SXM",   80.0,  989,  1979, 2.99, "NVLink"),
    "H100_80GB_PCIe":     GPU("H100 80GB PCIe",  80.0,  756,  1513, 2.49, "PCIe"),
    "H200_141GB":         GPU("H200 141GB",     141.0,  989,  1979, 3.49, "NVLink"),
    "B200_180GB":         GPU("B200 180GB",     180.0, 2250,  4500, 5.99, "NVLink"),
    "A100_80GB":          GPU("A100 80GB SXM",   80.0,  312,   624, 1.89, "NVLink"),
    "RTX6000_Ada_48GB":   GPU("RTX 6000 Ada",    48.0,   91,   182, 0.85, "PCIe"),
    "RTX6000_Pro_96GB":   GPU("RTX 6000 Pro Blackwell", 96.0, 126, 504, 1.15, "PCIe"),
    "L40S_48GB":          GPU("L40S 48GB",       48.0,   91,   362, 0.95, "PCIe"),
}


# ---- 학습 방식 -------------------------------------------------------------
TrainMethod = Literal["qlora", "lora_bf16", "full_zero3", "full_zero2"]


@dataclass
class TrainPlan:
    method: TrainMethod = "qlora"
    base_precision: str = "int4"          # QLoRA 는 NF4
    adapter_precision: str = "bf16"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_target_ratio: float = 0.06       # 전체 선형층 중 타겟 비율 (q,k,v,o,gate,up,down)
    seq_len: int = 4096
    micro_batch: int = 1
    grad_accum: int = 16
    optimizer: Literal["adamw_8bit", "adamw_bf16", "adafactor", "paged_adamw_8bit"] = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    flash_attention: bool = True
    num_gpus: int = 2
    gpu_key: str = "RTX6000_Pro_96GB"
    # 데이터
    train_samples: int = 30_000
    avg_tokens_per_sample: int = 1500
    epochs: float = 2.0


# ---- VRAM 계산 -------------------------------------------------------------
def _base_weight_bytes(plan: TrainPlan) -> float:
    return TOTAL_PARAMS * BYTES[plan.base_precision]


def _lora_params(plan: TrainPlan) -> float:
    """Trainable LoRA parameter count (approx)."""
    # 타겟 선형층의 입/출력이 대부분 hidden_size 수준이라고 가정.
    # 실제 MoE 라우팅·expert 별 어댑터 여부에 따라 더 커질 수 있음.
    # 공식: 2 * r * hidden * num_target_layers
    num_target = NUM_LAYERS * 7 * plan.lora_target_ratio / 0.06   # 정규화
    return 2 * plan.lora_rank * HIDDEN_SIZE * num_target


def _optimizer_state_bytes(plan: TrainPlan, trainable_params: float) -> float:
    if plan.optimizer in ("adamw_8bit", "paged_adamw_8bit"):
        # m, v in 8-bit + fp32 master (QLoRA 에서는 보통 bf16 master)
        return trainable_params * (1 + 1 + 4)
    if plan.optimizer == "adafactor":
        return trainable_params * 4
    # adamw_bf16: m, v bf16 + fp32 master copy
    return trainable_params * (2 + 2 + 4)


def _gradient_bytes(plan: TrainPlan, trainable_params: float) -> float:
    # gradient 정밀도는 어댑터 기준 (bf16)
    return trainable_params * BYTES[plan.adapter_precision]


def _activation_bytes(plan: TrainPlan) -> float:
    """Activation memory per GPU (very rough).
    FlashAttention + gradient checkpointing 가정.
    Rule of thumb: ~2 * seq * hidden * layers * micro_batch bytes (bf16 activations).
    checkpointing 적용 시 ~1/sqrt(L) 감소.
    """
    bytes_per_act = 2.0  # bf16
    raw = bytes_per_act * plan.seq_len * HIDDEN_SIZE * NUM_LAYERS * plan.micro_batch
    if plan.gradient_checkpointing:
        raw /= (NUM_LAYERS ** 0.5)
    if plan.flash_attention:
        raw *= 0.6  # FA2 는 attention activation 을 수수하게 줄임
    return raw


def _full_train_vram(plan: TrainPlan) -> float:
    """Full FT 는 대략 weight(bf16) + grad + optim(AdamW fp32) 모두 보관."""
    w = TOTAL_PARAMS * 2
    g = TOTAL_PARAMS * 2
    o = TOTAL_PARAMS * (4 + 4 + 4)  # m, v, master fp32
    return w + g + o


def estimate_vram(plan: TrainPlan) -> dict:
    gpu = GPUS[plan.gpu_key]
    trainable = _lora_params(plan) if plan.method in ("qlora", "lora_bf16") else TOTAL_PARAMS

    if plan.method == "qlora":
        base = _base_weight_bytes(plan)  # 4-bit frozen
    elif plan.method == "lora_bf16":
        base = TOTAL_PARAMS * 2
    elif plan.method in ("full_zero3",):
        base = _full_train_vram(plan) / plan.num_gpus
    else:
        base = _full_train_vram(plan)

    grad = _gradient_bytes(plan, trainable)
    optim = _optimizer_state_bytes(plan, trainable)
    act = _activation_bytes(plan)

    # Base model 도 ZeRO-3 일때는 sharded
    if plan.method == "qlora":
        # NF4 base 는 per-GPU sharded (FSDP or device_map) 가능
        base_per_gpu = base / plan.num_gpus
    elif plan.method == "lora_bf16":
        base_per_gpu = base / plan.num_gpus
    elif plan.method == "full_zero3":
        base_per_gpu = base  # 이미 나눔
    else:
        base_per_gpu = base

    total_per_gpu = base_per_gpu + grad + optim + act
    total_gb = total_per_gpu / (1024 ** 3)
    vram_budget_gb = gpu.vram_gb * plan.num_gpus * 0.92  # 92% 활용 가정

    return {
        "method": plan.method,
        "gpu": gpu.name,
        "num_gpus": plan.num_gpus,
        "trainable_params_M": trainable / 1e6,
        "base_weight_GB": base_per_gpu / 1024**3,
        "gradient_GB": grad / 1024**3,
        "optimizer_state_GB": optim / 1024**3,
        "activation_GB": act / 1024**3,
        "total_per_gpu_GB": total_gb,
        "vram_per_gpu_GB": gpu.vram_gb,
        "fits": total_gb <= gpu.vram_gb * 0.92,
        "total_vram_budget_GB": vram_budget_gb,
    }


# ---- 학습 시간 / 비용 ------------------------------------------------------
def estimate_training_time(plan: TrainPlan) -> dict:
    """Step-time 은 FLOPs / peak 로 이론치 계산 후 MFU 를 곱함.
    MoE 는 activated params 기준으로 forward/backward FLOPs 를 잡는다.
    Forward+backward ≈ 6 * active_params * tokens.
    """
    gpu = GPUS[plan.gpu_key]

    total_tokens = plan.train_samples * plan.avg_tokens_per_sample * plan.epochs
    flops = 6 * ACTIVE_PARAMS * total_tokens      # dense-equivalent

    # 정밀도에 따라 peak TFLOPs 선택
    peak_tflops = gpu.fp8_tflops if plan.base_precision in ("fp8", "nvfp4", "int4") else gpu.bf16_tflops
    peak_flops = peak_tflops * 1e12 * plan.num_gpus

    # MFU: QLoRA + PCIe + MoE 라우팅 오버헤드 감안
    mfu = 0.28 if plan.method == "qlora" else 0.35
    if gpu.interconnect == "PCIe" and plan.num_gpus > 1:
        mfu *= 0.85

    effective_flops = peak_flops * mfu
    seconds = flops / effective_flops
    hours = seconds / 3600

    cost_usd = hours * gpu.hourly_usd * plan.num_gpus

    # step/epoch
    global_batch = plan.micro_batch * plan.grad_accum * plan.num_gpus
    steps_per_epoch = plan.train_samples / global_batch
    total_steps = steps_per_epoch * plan.epochs

    return {
        "total_tokens_M": total_tokens / 1e6,
        "training_flops_P": flops / 1e15,   # petaFLOPs
        "mfu": mfu,
        "effective_tflops": effective_flops / 1e12,
        "training_hours": hours,
        "training_days": hours / 24,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "global_batch": global_batch,
        "est_cost_usd": cost_usd,
    }


def suggest_data_scale(target: Literal["reasoning_sft", "lang_dpo", "dapt"]) -> dict:
    """경험적 데이터 규모 권고."""
    presets = {
        "reasoning_sft": {
            "min_samples": 10_000,
            "recommended_samples": 30_000,
            "strong_samples": 80_000,
            "avg_tokens": 1800,
            "rationale": "한국어 CoT: 10K 에서 신호, 30K 에서 Horangi 점수 반등, 80K+ 로 포화",
        },
        "lang_dpo": {
            "min_samples": 8_000,
            "recommended_samples": 20_000,
            "strong_samples": 50_000,
            "avg_tokens": 2500,
            "rationale": "언어 드리프트 DPO: 롱컨텍스트 페어 20K 면 유지율 개선 뚜렷",
        },
        "dapt": {
            "min_samples": 50_000_000,
            "recommended_samples": 200_000_000,
            "strong_samples": 500_000_000,
            "avg_tokens": 2048,
            "rationale": "한국어 계속 학습은 수백억 토큰 필요 — QLoRA 범위 초과",
        },
    }
    return presets[target]


if __name__ == "__main__":
    import json
    plan = TrainPlan()
    out = {
        "plan": asdict(plan),
        "vram": estimate_vram(plan),
        "time": estimate_training_time(plan),
        "data_guidance": suggest_data_scale("reasoning_sft"),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
