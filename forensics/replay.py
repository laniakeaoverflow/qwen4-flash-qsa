"""Frozen-boundary (`h15`) provenance, compact route replay encoding, and 4-axis factorial configs.

Implements the exact Qwen4-35B-A3B replay contracts:
  - `BoundaryProvenance` & `BoundaryState`: enforces that `h15` is captured ONLY after pending
    L15 residual addition is materialized at L16 entry (before L16's attention hyper-connection
    mixer), explicitly preventing the vLLM delayed-residual hook bug.
  - Compact `uint16` QSA `topg` encoding (`0xFFFF` sentinel for `-1` padding; supports up to
    65,534 complete 4-token groups = 262,136 tokens) backed by `flash_qsa.validate.validate_topg_contract`.
  - Compact `uint8` MoE Top-8 logical expert ID encoding with strict bounds & uniqueness checks.
  - `ReplayConfig`: the 2^4 = 16-condition causal intervention axes (GDN, QSA, MoE, Boundary H).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Literal

import torch

from flash_qsa.validate import GROUP_SIZE, MAX_GROUPS, validate_topg_contract

QWEN4_TOTAL_LAYERS = 40
QWEN4_SUFFIX_START = 16
QWEN4_QSA_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_SUFFIX_QSA_LAYERS: tuple[int, ...] = (19, 23, 27, 31, 35, 39)
QWEN4_NUM_EXPERTS = 256
QWEN4_MOE_TOP_K = 8
QWEN4_HC_COUNT = 4
QWEN4_HIDDEN_SIZE = 2048
QSA_TOKEN_BUDGET = 2048
QSA_SPARSE_THRESHOLD_TOKENS = QSA_TOKEN_BUDGET + GROUP_SIZE - 1  # 2051 -> sparse starts at 2052
QSA_UINT16_PAD = 0xFFFF  # 65535 sentinel for -1 padding
REQUIRED_BOUNDARY_CAPTURE_POINT = "l16_entry_post_combine"


def qsa_layer_uses_sparse_routing(
    seq_len: int,
    *,
    token_budget: int = QSA_TOKEN_BUDGET,
    group_size: int = GROUP_SIZE,
) -> bool:
    """Return True iff `seq_len` exceeds the dense causal threshold (`2051` for Qwen4-35B-A3B).

    At `seq_len == 2051`, there are `2051 // 4 == 512` complete groups plus a 3-token tail, so all
    complete groups fit in the 512-group budget. At `seq_len == 2052`, `513` complete groups exist
    and the sparse indexer must drop at least one group.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    return seq_len > (token_budget + group_size - 1)


@dataclass(frozen=True)
class ReplayConfig:
    """Independent replay switches for the four causal intervention axes (2^4 = 16 conditions).

    Note: these are intervention axes, NOT mutually independent noise sources — e.g. enabling
    `use_rollout_h15=True` simultaneously absorbs upstream L0..L15 GDN, QSA, MoE, HC, and PLE
    divergences into the captured boundary.
    """

    gdn_mode: Literal["trainer_chunkwise", "matched_rollout"] = "trainer_chunkwise"
    qsa_route_replay: bool = False
    moe_route_replay: bool = False
    use_rollout_h15: bool = False

    def __post_init__(self) -> None:
        if self.gdn_mode not in ("trainer_chunkwise", "matched_rollout"):
            raise ValueError(f"Invalid gdn_mode: {self.gdn_mode!r}")

    def label(self) -> str:
        g = 1 if self.gdn_mode == "matched_rollout" else 0
        q = int(self.qsa_route_replay)
        m = int(self.moe_route_replay)
        h = int(self.use_rollout_h15)
        return f"G{g}_Q{q}_M{m}_H{h}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def factorial_grid(cls) -> list[ReplayConfig]:
        """Return all 16 deterministic configurations in canonical G, Q, M, H order."""
        configs: list[ReplayConfig] = []
        for g_mode, q_rep, m_rep, h_rep in product(
            ("trainer_chunkwise", "matched_rollout"),
            (False, True),
            (False, True),
            (False, True),
        ):
            configs.append(
                cls(
                    gdn_mode=g_mode,
                    qsa_route_replay=q_rep,
                    moe_route_replay=m_rep,
                    use_rollout_h15=h_rep,
                )
            )
        return configs


@dataclass(frozen=True)
class BoundaryProvenance:
    """Strict provenance metadata for a materialized four-stream `h15` boundary tensor."""

    model_revision: str
    adapter_hash: str
    source_engine: str
    prefix_end_layer: int = QWEN4_SUFFIX_START
    capture_point: str = REQUIRED_BOUNDARY_CAPTURE_POINT
    materialized_post_pending_residual: bool = True
    hc_count: int = QWEN4_HC_COUNT
    hidden_size: int = QWEN4_HIDDEN_SIZE

    def validate(self) -> None:
        if not self.model_revision or not self.model_revision.strip():
            raise ValueError("BoundaryProvenance.model_revision must be non-empty")
        if not self.adapter_hash or not self.adapter_hash.strip():
            raise ValueError("BoundaryProvenance.adapter_hash must be non-empty")
        if not self.source_engine or not self.source_engine.strip():
            raise ValueError("BoundaryProvenance.source_engine must be non-empty")
        if self.prefix_end_layer != QWEN4_SUFFIX_START:
            raise ValueError(
                f"Expected prefix_end_layer={QWEN4_SUFFIX_START} for Qwen4 suffix engine, "
                f"got {self.prefix_end_layer}"
            )
        if self.capture_point != REQUIRED_BOUNDARY_CAPTURE_POINT:
            raise ValueError(
                f"Unsafe boundary capture_point {self.capture_point!r}: must be "
                f"{REQUIRED_BOUNDARY_CAPTURE_POINT!r} (materialized four-stream residual after "
                "pending L15 injection at L16 entry, before L16's attention mixer)"
            )
        if not self.materialized_post_pending_residual:
            raise ValueError(
                "Boundary state must have materialized_post_pending_residual=True; vLLM delays "
                "previous-block residual addition across Hyper-Connection block boundaries"
            )
        if self.hc_count != QWEN4_HC_COUNT or self.hidden_size != QWEN4_HIDDEN_SIZE:
            raise ValueError(
                f"Expected Qwen4 boundary geometry (hc_count={QWEN4_HC_COUNT}, hidden_size={QWEN4_HIDDEN_SIZE}), "
                f"got ({self.hc_count}, {self.hidden_size})"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoundaryProvenance:
        obj = cls(
            model_revision=str(data["model_revision"]),
            adapter_hash=str(data["adapter_hash"]),
            source_engine=str(data["source_engine"]),
            prefix_end_layer=int(data.get("prefix_end_layer", QWEN4_SUFFIX_START)),
            capture_point=str(data.get("capture_point", REQUIRED_BOUNDARY_CAPTURE_POINT)),
            materialized_post_pending_residual=bool(data.get("materialized_post_pending_residual", False)),
            hc_count=int(data.get("hc_count", QWEN4_HC_COUNT)),
            hidden_size=int(data.get("hidden_size", QWEN4_HIDDEN_SIZE)),
        )
        obj.validate()
        return obj


@dataclass
class BoundaryState:
    """Materialized four-stream residual tensor at L16 entry with validated provenance.

    Accepted physical shapes:
      - Engine layout:      `[1, T, 8192]` (`hc_count * hidden_size`)
      - Four-stream layout: `[T, 4, 2048]`
    """

    tensor: torch.Tensor
    provenance: BoundaryProvenance

    def __post_init__(self) -> None:
        validate_boundary_h15(self)

    @property
    def seq_len(self) -> int:
        if self.tensor.ndim == 3 and self.tensor.shape[0] == 1 and self.tensor.shape[2] == QWEN4_HC_COUNT * QWEN4_HIDDEN_SIZE:
            return int(self.tensor.shape[1])
        return int(self.tensor.shape[0])

    def as_engine_layout(self) -> torch.Tensor:
        """Return contiguous `[1, T, 8192]` view/tensor for `engine.suffix.run_r9_stack_backward`."""
        flat_dim = self.provenance.hc_count * self.provenance.hidden_size
        if self.tensor.ndim == 3 and self.tensor.shape[0] == 1 and self.tensor.shape[2] == flat_dim:
            return self.tensor.contiguous()
        return self.tensor.contiguous().view(1, self.seq_len, flat_dim)

    def as_four_stream(self) -> torch.Tensor:
        """Return contiguous `[T, 4, 2048]` four-stream view/tensor."""
        if (
            self.tensor.ndim == 3
            and self.tensor.shape[1] == self.provenance.hc_count
            and self.tensor.shape[2] == self.provenance.hidden_size
        ):
            return self.tensor.contiguous()
        return self.tensor.contiguous().view(
            self.seq_len, self.provenance.hc_count, self.provenance.hidden_size
        )


def validate_boundary_h15(
    boundary: BoundaryState,
    *,
    expected_seq_lens: tuple[int, ...] | None = None,
) -> None:
    """Validate `BoundaryState` provenance, dtype, shape, and numerical finiteness."""
    boundary.provenance.validate()
    t = boundary.tensor
    if t.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"boundary_h15 dtype must be bfloat16 or float32, got {t.dtype}")
    if t.ndim != 3:
        raise ValueError(
            f"Expected 3D boundary_h15 ([1, T, 8192] or [T, 4, 2048]), got {tuple(t.shape)}"
        )

    flat_dim = boundary.provenance.hc_count * boundary.provenance.hidden_size
    is_engine_layout = t.shape[0] == 1 and t.shape[2] == flat_dim
    is_four_stream = (
        t.shape[1] == boundary.provenance.hc_count and t.shape[2] == boundary.provenance.hidden_size
    )
    if not (is_engine_layout or is_four_stream):
        raise ValueError(
            f"Invalid boundary_h15 shape {tuple(t.shape)}; expected [1, T, {flat_dim}] or "
            f"[T, {boundary.provenance.hc_count}, {boundary.provenance.hidden_size}]"
        )

    seq_len = int(t.shape[1] if is_engine_layout else t.shape[0])
    if seq_len < 1:
        raise ValueError(f"boundary_h15 seq_len must be >= 1, got {seq_len}")
    if expected_seq_lens is not None and seq_len not in expected_seq_lens:
        raise ValueError(
            f"boundary_h15 seq_len={seq_len} not in expected lengths {expected_seq_lens}"
        )
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError("boundary_h15 contains NaN or Inf values")


def encode_qsa_topg_uint16(
    topg: torch.Tensor,
    *,
    t_total: int,
    q_offset: int = 0,
) -> torch.Tensor:
    """Validate QSA `topg` (`int32`, `-1` padding) and pack into compact `uint16` (`0xFFFF` padding).

    Validates exact causality, bounds, and per-row uniqueness via `flash_qsa.validate.validate_topg_contract`.
    Supports sequences with `t_total // 4 < 65535` (up to `262,139` tokens); raises `OverflowError`
    above that limit so callers retain `int32`.
    """
    if topg.ndim != 2:
        raise ValueError(f"Expected 2D topg [M, K], got {tuple(topg.shape)}")
    topg_c = topg.contiguous()
    validate_topg_contract(
        topg_c,
        n_q=int(topg_c.shape[0]),
        t_total=t_total,
        q_offset=q_offset,
        strict_indices=True,
    )
    max_complete_groups = t_total // GROUP_SIZE
    if max_complete_groups >= QSA_UINT16_PAD:
        raise OverflowError(
            f"Sequence length t_total={t_total} has {max_complete_groups} complete 4-token groups, "
            f"which reaches uint16 padding sentinel {QSA_UINT16_PAD}; store topg in int32 instead"
        )
    packed_i32 = torch.where(
        topg_c < 0,
        torch.full_like(topg_c, QSA_UINT16_PAD),
        topg_c,
    )
    return packed_i32.to(torch.uint16).contiguous()


def decode_qsa_topg_uint16(
    encoded: torch.Tensor,
    *,
    t_total: int,
    q_offset: int = 0,
    validate: bool = True,
) -> torch.Tensor:
    """Decode `uint16` packed QSA routes (`0xFFFF` -> `-1`) into contiguous `int32` and validate."""
    if encoded.ndim != 2:
        raise ValueError(f"Expected 2D encoded QSA routes [M, K], got {tuple(encoded.shape)}")
    if encoded.dtype != torch.uint16:
        raise ValueError(f"Expected uint16 encoded QSA routes, got {encoded.dtype}")
    as_i32 = encoded.to(torch.int32)
    decoded = torch.where(
        as_i32 == QSA_UINT16_PAD,
        torch.full_like(as_i32, -1),
        as_i32,
    ).contiguous()
    if validate:
        validate_topg_contract(
            decoded,
            n_q=int(decoded.shape[0]),
            t_total=t_total,
            q_offset=q_offset,
            strict_indices=True,
        )
    return decoded


def _validate_moe_expert_ids(
    expert_ids: torch.Tensor,
    *,
    num_experts: int = QWEN4_NUM_EXPERTS,
    top_k: int = QWEN4_MOE_TOP_K,
) -> None:
    if expert_ids.ndim != 2:
        raise ValueError(f"Expected 2D MoE expert_ids [T_route, top_k], got {tuple(expert_ids.shape)}")
    if int(expert_ids.shape[1]) != top_k:
        raise ValueError(f"Expected MoE top_k={top_k}, got shape {tuple(expert_ids.shape)}")
    if num_experts < top_k or num_experts > 256:
        raise ValueError(f"uint8 MoE route encoding requires {top_k} <= num_experts <= 256, got {num_experts}")
    if expert_ids.shape[0] == 0:
        return
    ids_i64 = expert_ids.to(torch.int64)
    if bool((ids_i64 < 0).any().item()) or bool((ids_i64 >= num_experts).any().item()):
        lo = int(ids_i64.min().item())
        hi = int(ids_i64.max().item())
        raise ValueError(f"MoE expert IDs out of range [0, {num_experts}): observed [{lo}, {hi}]")
    if top_k > 1:
        sorted_ids, _ = torch.sort(ids_i64, dim=1)
        dup = sorted_ids[:, 1:] == sorted_ids[:, :-1]
        if bool(dup.any().item()):
            idx = dup.nonzero(as_tuple=False)[0]
            r, c = int(idx[0].item()), int(idx[1].item())
            bad_e = int(sorted_ids[r, c].item())
            raise ValueError(
                f"Duplicate MoE expert ID {bad_e} selected in token row {r}; top-{top_k} experts must be unique"
            )


def encode_moe_routes_uint8(
    expert_ids: torch.Tensor,
    *,
    num_experts: int = QWEN4_NUM_EXPERTS,
    top_k: int = QWEN4_MOE_TOP_K,
) -> torch.Tensor:
    """Validate logical MoE Top-K expert IDs (0..num_experts-1) and encode as contiguous `uint8`."""
    if expert_ids.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"MoE expert_ids must be an integer tensor, got {expert_ids.dtype}")
    _validate_moe_expert_ids(expert_ids, num_experts=num_experts, top_k=top_k)
    return expert_ids.to(torch.uint8).contiguous()


def decode_moe_routes_uint8(
    encoded: torch.Tensor,
    *,
    num_experts: int = QWEN4_NUM_EXPERTS,
    top_k: int = QWEN4_MOE_TOP_K,
) -> torch.Tensor:
    """Decode `uint8` MoE routes into validated contiguous `int64` logical expert IDs."""
    if encoded.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 encoded MoE routes, got {encoded.dtype}")
    _validate_moe_expert_ids(encoded, num_experts=num_experts, top_k=top_k)
    return encoded.to(torch.int64).contiguous()
