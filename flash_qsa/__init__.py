"""Standalone Direct-Gather Triton Flash-QSA for Qwen4-35B-A3B.

Zero dependency on Transformers, PEFT, or FLA.
"""
from .reference import reference_qsa_fp64, reference_qsa_sampled_rows_fp64, selected_tokens_for_query
from .triton_flash_qsa import (
    TRITON_AVAILABLE,
    flash_qsa,
    triton_flash_qsa_autograd,
    triton_flash_qsa_bwd,
    triton_flash_qsa_fwd,
)
from .validate import (
    GQA_RATIO,
    GROUP_SIZE,
    HEAD_DIM,
    MAX_GROUPS,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    allocate_matching_kv_accumulator,
    validate_qsa_inputs,
    validate_topg_contract,
)

__all__ = [
    "GQA_RATIO",
    "GROUP_SIZE",
    "HEAD_DIM",
    "MAX_GROUPS",
    "NUM_KV_HEADS",
    "NUM_Q_HEADS",
    "TRITON_AVAILABLE",
    "allocate_matching_kv_accumulator",
    "flash_qsa",
    "reference_qsa_fp64",
    "reference_qsa_sampled_rows_fp64",
    "selected_tokens_for_query",
    "triton_flash_qsa_autograd",
    "triton_flash_qsa_bwd",
    "triton_flash_qsa_fwd",
    "validate_qsa_inputs",
    "validate_topg_contract",
]
