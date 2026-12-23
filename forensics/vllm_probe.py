"""vLLM Stage-0 instrumentation helpers, L16 `h15` boundary capture, and 5-level LoRA probe suite.

Designed to be 100% unit-testable on CPU with mock decoder modules while matching the exact
upstream `vllm/models/qwen4_exp/nvidia/{model.py, qsa.py, hyperconnection.py}` contracts:
  1. Delayed residual boundary guard: `VLLML16BoundaryCapture` hooks the materialized 4-stream
     state AFTER pending L15 residual addition at entry to L16 (before L16's attention mixer).
  2. 5-level LoRA probe matrix isolating vLLM's `fuse_indexer_projection` switch (`lora_config is
     None`) separately from zero-delta LoRA, active nonzero LoRA, and BF16-merged weights.
  3. Explicit next-token alignment (`T - 1` vs `T`) for vLLM's `--enable-return-routed-experts`.
  4. Causal QSA compressed block-ID normalization into `flash_qsa`-validated `int32` / `uint16`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal

import torch
import torch.nn as nn

from flash_qsa.validate import validate_topg_contract
from .metrics import VectorDiscrepancyMetrics, compute_vector_discrepancy
from .replay import (
    QWEN4_HC_COUNT,
    QWEN4_HIDDEN_SIZE,
    QWEN4_MOE_TOP_K,
    QWEN4_NUM_EXPERTS,
    QWEN4_SUFFIX_QSA_LAYERS,
    QWEN4_SUFFIX_START,
    REQUIRED_BOUNDARY_CAPTURE_POINT,
    BoundaryProvenance,
    BoundaryState,
    encode_moe_routes_uint8,
)

LoRAProbeMode = Literal[
    "base_no_lora",
    "lora_enabled_inactive",
    "lora_zero_delta",
    "lora_controlled_nonzero",
    "lora_merged_bf16",
]

LORA_PROBE_MODES: tuple[LoRAProbeMode, ...] = (
    "base_no_lora",
    "lora_enabled_inactive",
    "lora_zero_delta",
    "lora_controlled_nonzero",
    "lora_merged_bf16",
)


@dataclass(frozen=True)
class LoRAProbeSpec:
    """One level of the 5-level vLLM LoRA numerical confound diagnostic matrix."""

    mode: LoRAProbeMode
    enable_lora_flag: bool
    active_adapter: bool
    merged_bf16: bool
    expected_fuse_indexer_projection: bool
    diagnostic_purpose: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_five_level_lora_probe_specs() -> list[LoRAProbeSpec]:
    """Return the five ordered Stage-0 LoRA diagnostic configurations (Astra §2.1)."""
    return [
        LoRAProbeSpec(
            mode="base_no_lora",
            enable_lora_flag=False,
            active_adapter=False,
            merged_bf16=False,
            expected_fuse_indexer_projection=True,
            diagnostic_purpose="Clean BF16 base reference without LoRA engine flags.",
        ),
        LoRAProbeSpec(
            mode="lora_enabled_inactive",
            enable_lora_flag=True,
            active_adapter=False,
            merged_bf16=False,
            expected_fuse_indexer_projection=False,
            diagnostic_purpose=(
                "Isolates vLLM's `fuse_indexer_projection = (lora_config is None)` path switch "
                "before any adapter is activated."
            ),
        ),
        LoRAProbeSpec(
            mode="lora_zero_delta",
            enable_lora_flag=True,
            active_adapter=True,
            merged_bf16=False,
            expected_fuse_indexer_projection=False,
            diagnostic_purpose=(
                "Active dynamic LoRA with exact zero delta (B=0); isolates dynamic LoRA kernel "
                "dispatch overhead and numerical noise at zero mathematical perturbation."
            ),
        ),
        LoRAProbeSpec(
            mode="lora_controlled_nonzero",
            enable_lora_flag=True,
            active_adapter=True,
            merged_bf16=False,
            expected_fuse_indexer_projection=False,
            diagnostic_purpose=(
                "Active dynamic QSA-only LoRA with calibrated Frobenius norm; verifies every "
                "target projection measurably affects serving outputs."
            ),
        ),
        LoRAProbeSpec(
            mode="lora_merged_bf16",
            enable_lora_flag=False,
            active_adapter=False,
            merged_bf16=True,
            expected_fuse_indexer_projection=True,
            diagnostic_purpose=(
                "Immutable-base FP32->BF16 merged publication; isolates BF16 rounding erasure "
                "and merged vs unmerged serving differences."
            ),
        ),
    ]


def build_vllm_stage0_command(
    model_path: str = "Qwen/Qwen4-35B-A3B",
    *,
    max_model_len: int = 32768,
    max_num_seqs: int = 8,
    gpu_memory_utilization: float = 0.85,
    kv_cache_dtype: str = "auto",
    indexer_kv_dtype: str = "bf16",
    enable_lora: bool = False,
    max_lora_rank: int = 32,
    enforce_eager: bool = True,
    return_routed_experts: bool = True,
    port: int = 8000,
) -> list[str]:
    """Construct the exact diagnostic vLLM serve command for single-H200 BF16 Stage-0 verification."""
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--tensor-parallel-size",
        "1",
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--tokenizer-mode",
        "hf",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--kv-cache-dtype",
        kv_cache_dtype,
        "--attention-config.indexer_kv_dtype",
        indexer_kv_dtype,
        "--port",
        str(port),
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    if return_routed_experts:
        # Upstream vLLM requires prefix caching for built-in routed expert capture;
        # callers must isolate requests via unique cache keys during diagnostics.
        cmd.extend(["--enable-prefix-caching", "--enable-return-routed-experts"])
    if enable_lora:
        cmd.extend(["--enable-lora", "--max-lora-rank", str(max_lora_rank)])
    return cmd


class VLLML16BoundaryCapture:
    """Capture materialized four-stream `h15` at L16 entry AFTER pending L15 residual combination.

    vLLM's Qwen4 decoder delays residual injection across layer boundaries (`prev_block_output`,
    `prev_injection`) and materializes the full four-stream state inside L16's `combine_and_mix`
    (or `attn_hyper_connection`) BEFORE L16's attention projection consumes it.

    Pass an `extractor` matching the pinned vLLM module's output signature (defaulting to element 1
    of `(x_attn, hyper_in, inj_w)` if a tuple of length >= 2, or the tensor itself when hooked
    directly on a combine-only submodule).
    """

    def __init__(
        self,
        *,
        model_revision: str,
        adapter_hash: str = "base",
        source_engine: str = "vllm",
        extractor: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        self.model_revision = model_revision
        self.adapter_hash = adapter_hash
        self.source_engine = source_engine
        self._extractor = extractor
        self._chunks: list[torch.Tensor] = []
        self._handle: Any = None

    def _extract_tensor(self, output: Any) -> torch.Tensor:
        if self._extractor is not None:
            t = self._extractor(output)
        elif isinstance(output, tuple):
            # Matches `(x_attn, hyper_in, inj_w)` where `hyper_in` is the materialized 4-stream state.
            if len(output) < 2 or not isinstance(output[1], torch.Tensor):
                raise ValueError(
                    "Expected tuple output `(x_attn, hyper_in, ...)` with tensor at index 1; "
                    "pass a custom `extractor` for non-standard hook points."
                )
            t = output[1]
        elif isinstance(output, torch.Tensor):
            t = output
        else:
            raise TypeError(f"Unsupported hook output type: {type(output)!r}")

        t_cpu = t.detach().cpu()
        flat_dim = QWEN4_HC_COUNT * QWEN4_HIDDEN_SIZE
        if t_cpu.ndim == 3 and t_cpu.shape[0] == 1 and t_cpu.shape[2] == flat_dim:
            t_cpu = t_cpu.view(t_cpu.shape[1], QWEN4_HC_COUNT, QWEN4_HIDDEN_SIZE)
        elif t_cpu.ndim == 2 and t_cpu.shape[1] == flat_dim:
            t_cpu = t_cpu.view(t_cpu.shape[0], QWEN4_HC_COUNT, QWEN4_HIDDEN_SIZE)
        elif t_cpu.ndim == 3 and t_cpu.shape[1] == QWEN4_HC_COUNT and t_cpu.shape[2] == QWEN4_HIDDEN_SIZE:
            pass
        else:
            raise ValueError(
                f"Captured L16 entry tensor has unexpected shape {tuple(t_cpu.shape)}; "
                f"expected [T, 4, 2048], [T, 8192], or [1, T, 8192]"
            )
        return t_cpu.contiguous()

    def attach(self, l16_combine_module: nn.Module) -> VLLML16BoundaryCapture:
        if self._handle is not None:
            raise RuntimeError("VLLML16BoundaryCapture is already attached; call remove() first")

        def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            self._chunks.append(self._extract_tensor(output))

        self._handle = l16_combine_module.register_forward_hook(_hook)
        return self

    def clear(self) -> None:
        self._chunks.clear()

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def build_boundary_state(self, *, expected_seq_lens: tuple[int, ...] | None = None) -> BoundaryState:
        if not self._chunks:
            raise RuntimeError("No L16 boundary activations were captured")
        full = torch.cat(self._chunks, dim=0).contiguous()  # [T_cap, 4, 2048]
        prov = BoundaryProvenance(
            model_revision=self.model_revision,
            adapter_hash=self.adapter_hash,
            source_engine=self.source_engine,
            prefix_end_layer=QWEN4_SUFFIX_START,
            capture_point=REQUIRED_BOUNDARY_CAPTURE_POINT,
            materialized_post_pending_residual=True,
        )
        state = BoundaryState(tensor=full, provenance=prov)
        if expected_seq_lens is not None and state.seq_len not in expected_seq_lens:
            raise ValueError(
                f"Captured h15 seq_len={state.seq_len} not in expected lengths {expected_seq_lens}"
            )
        return state


def validate_h15_against_reference(
    h15_serve: BoundaryState,
    h15_ref: BoundaryState,
    *,
    min_cosine: float = 0.999,
) -> tuple[VectorDiscrepancyMetrics, bool]:
    """Compare serving-captured `h15` against an independent HF/prefix reference on identical tokens.

    Catches delayed-residual hook bugs immediately: omitting L15's pending residual typically drops
    cosine similarity well below `0.95` and spikes `rel_l2 > 0.25`.
    """
    a = h15_ref.as_four_stream()
    b = h15_serve.as_four_stream()
    t_cmp = min(int(a.shape[0]), int(b.shape[0]))
    if abs(int(a.shape[0]) - int(b.shape[0])) > 1:
        raise ValueError(
            f"Incompatible boundary lengths for comparison: ref={int(a.shape[0])}, serve={int(b.shape[0])}"
        )
    metrics = compute_vector_discrepancy(a[:t_cmp], b[:t_cmp])
    passed = metrics.cosine_similarity >= float(min_cosine)
    return metrics, passed


class VLLMQSARouteCapture:
    """Capture per-layer QSA compressed block IDs across prefill + decode steps and validate causality."""

    def __init__(
        self,
        layer_indices: tuple[int, ...] = QWEN4_SUFFIX_QSA_LAYERS,
        *,
        extractor: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self._extractor = extractor
        self._chunks: dict[int, list[torch.Tensor]] = {li: [] for li in self.layer_indices}
        self._handles: list[Any] = []

    def attach(self, indexer_modules: dict[int, nn.Module]) -> VLLMQSARouteCapture:
        if self._handles:
            raise RuntimeError("VLLMQSARouteCapture is already attached; call remove() first")
        for li in self.layer_indices:
            if li not in indexer_modules:
                raise KeyError(f"Missing QSA indexer module for layer {li}")

            def _make_hook(layer_id: int):
                def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                    raw = self._extractor(output) if self._extractor is not None else output
                    if not isinstance(raw, torch.Tensor) or raw.ndim != 2:
                        raise ValueError(
                            f"Expected 2D QSA route tensor [M, K] from L{layer_id} indexer, got {type(raw)!r}"
                        )
                    self._chunks[layer_id].append(raw.detach().cpu().to(torch.int32).contiguous())

                return _hook

            self._handles.append(indexer_modules[li].register_forward_hook(_make_hook(li)))
        return self

    def clear(self) -> None:
        for li in self.layer_indices:
            self._chunks[li].clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def collect_validated(
        self,
        *,
        t_total: int,
        q_offset: int = 0,
    ) -> dict[int, torch.Tensor]:
        """Concatenate prefill + decode QSA selections and enforce strict causal/uniqueness checks."""
        out: dict[int, torch.Tensor] = {}
        for li in self.layer_indices:
            if not self._chunks[li]:
                raise RuntimeError(f"No QSA routes captured for layer L{li}")
            cat = torch.cat(self._chunks[li], dim=0).contiguous()
            t_r = int(cat.shape[0])
            if t_r not in (t_total - 1, t_total):
                raise ValueError(
                    f"Captured QSA route length for L{li} is {t_r}, expected T-1 ({t_total - 1}) or T ({t_total})"
                )
            validate_topg_contract(cat, n_q=t_r, t_total=t_total, q_offset=q_offset, strict_indices=True)
            out[li] = cat
        return out


def align_vllm_routed_experts(
    raw_routed_experts: torch.Tensor,
    *,
    seq_len: int,
    target_layer_indices: tuple[int, ...] | list[int],
    source_layer_offset: int = 0,
    num_experts: int = QWEN4_NUM_EXPERTS,
    top_k: int = QWEN4_MOE_TOP_K,
) -> dict[int, torch.Tensor]:
    """Normalize vLLM routed-expert tensor `[T_route, N_layers, top_k]` into validated per-layer `uint8`.

    Explicitly enforces vLLM's generation next-token shift contract:
      - During autoregressive generation, the final sampled token `T - 1` has no processed forward
        row, so `T_route == seq_len - 1` (covering forward positions `0..T-2`).
      - During full-sequence prefill/scoring, `T_route == seq_len`.
      - Any other length raises `ValueError` immediately to prevent silent 1-token shifts.
    """
    if raw_routed_experts.ndim != 3:
        raise ValueError(
            f"Expected 3D vLLM routed_experts [T_route, N_layers, top_k], got {tuple(raw_routed_experts.shape)}"
        )
    t_r, n_layers, k_obs = (int(x) for x in raw_routed_experts.shape)
    if t_r not in (seq_len - 1, seq_len):
        raise ValueError(
            f"vLLM routed_experts length T_route={t_r} incompatible with seq_len={seq_len}; "
            f"expected {seq_len - 1} (generation) or {seq_len} (full scoring)"
        )
    if k_obs != top_k:
        raise ValueError(f"Expected MoE top_k={top_k}, got {k_obs}")

    out: dict[int, torch.Tensor] = {}
    for li in target_layer_indices:
        local_idx = int(li) - int(source_layer_offset)
        if not (0 <= local_idx < n_layers):
            raise IndexError(
                f"Target layer L{li} maps to local index {local_idx}, out of range [0, {n_layers})"
            )
        layer_ids = raw_routed_experts[:, local_idx, :].detach().cpu().contiguous()
        out[int(li)] = encode_moe_routes_uint8(layer_ids, num_experts=num_experts, top_k=top_k)
    return out
