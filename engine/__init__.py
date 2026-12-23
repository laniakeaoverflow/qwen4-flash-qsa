"""Single-H200 R9 training engine for Qwen4-35B-A3B (frozen L0-L15 prefix + trainable L16-L39 suffix)."""
from .loss import chunked_cross_entropy_and_dh
from .model import (
    DEFAULT_LORA_TARGET_SUFFIXES,
    apply_rope_single,
    grouped_mm_experts_forward,
    patch_bf16_cast_lora,
    patch_moe_grouped_mm,
)
from .offload import PreAllocatedPinnedPool, StreamTransferTimer, select_stored_layers_gdn_only

__all__ = [
    "DEFAULT_LORA_TARGET_SUFFIXES",
    "PreAllocatedPinnedPool",
    "StreamTransferTimer",
    "apply_rope_single",
    "chunked_cross_entropy_and_dh",
    "grouped_mm_experts_forward",
    "patch_bf16_cast_lora",
    "patch_moe_grouped_mm",
    "select_stored_layers_gdn_only",
]
