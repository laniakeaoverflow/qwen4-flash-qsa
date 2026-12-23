"""LoRA target inventory, frozen-prefix compatibility, diagnostic adapters, and merge validation.

Guards against four real failure modes in Qwen4-35B-A3B RL publication:
  1. Prefix invalidation: silently reusing base-model `h15` with an adapter that modifies layers
     inside `L0..L15` (such as the all-depth HF Pi QSA adapter modifying L3, L7, L11, L15).
  2. Engine path switch: enabling LoRA in vLLM toggles `fuse_indexer_projection` even at zero delta;
     `build_diagnostic_lora_weights(mode='zero')` isolates this effect cleanly.
  3. Repeated merge drift: `merge_lora_into_bf16_base` always reconstructs from the immutable BF16
     base in FP32 before casting once to BF16, never mutating or add/subtracting in place.
  4. BF16 rounding erasure: `MergeFidelityStats` quantifies retained energy and zeroed entries when
     small FP32 LoRA updates are rounded into BF16 serving weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch

from .replay import BoundaryProvenance, QWEN4_SUFFIX_START

QSA_ONLY_TARGET_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
)

FULL_SUFFIX_TARGET_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass(frozen=True)
class AdapterInventory:
    """Structured audit of which layers and module families a LoRA adapter modifies."""

    prefix_end_layer: int
    total_modules: int
    modified_layers: tuple[int, ...]
    prefix_modified_layers: tuple[int, ...]
    suffix_modified_layers: tuple[int, ...]
    qsa_modules: tuple[str, ...]
    gdn_modules: tuple[str, ...]
    shared_expert_modules: tuple[str, ...]
    routed_expert_or_gate_modules: tuple[str, ...]
    other_modules: tuple[str, ...]

    @property
    def is_suffix_only(self) -> bool:
        return len(self.prefix_modified_layers) == 0 and len(self.other_modules) == 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_suffix_only"] = self.is_suffix_only
        return d


@dataclass(frozen=True)
class MergeFidelityStats:
    """Exact measurement of BF16 rounding loss when publishing FP32 LoRA into BF16 serving weights."""

    module_name: str
    shape: tuple[int, int]
    intended_delta_frob: float
    realized_delta_frob: float
    rounding_error_frob: float
    retained_energy_ratio: float  # Note: Frobenius norm ratio ||ΔW_real||_F / ||ΔW_int||_F (kept for JSON compat)
    zeroed_element_fraction: float
    delta_cosine: float
    max_abs_rounding_error: float

    @property
    def retained_norm_ratio(self) -> float:
        return self.retained_energy_ratio

    @property
    def relative_reconstruction_error(self) -> float:
        return self.rounding_error_frob / self.intended_delta_frob if self.intended_delta_frob > 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PublicationManifest:
    """Auditable manifest capturing adapter identity, publication mode, and merge fidelity."""

    base_model_repo: str
    base_model_revision: str
    adapter_fingerprint: str
    publication_mode: Literal["unmerged_dynamic", "merged_bf16", "zero_diagnostic"]
    lora_r: int
    lora_alpha: float
    policy_step: int
    inventory: AdapterInventory
    merge_stats: tuple[MergeFidelityStats, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model_repo": self.base_model_repo,
            "base_model_revision": self.base_model_revision,
            "adapter_fingerprint": self.adapter_fingerprint,
            "publication_mode": self.publication_mode,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "policy_step": self.policy_step,
            "inventory": self.inventory.to_dict(),
            "merge_stats": [m.to_dict() for m in self.merge_stats],
            "metadata": dict(self.metadata),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p


def _normalize_adapter_module_name(key: str) -> str:
    """Strip LoRA parameter suffixes (`.lora_A...`, `.lora_B...`, `.weight`) to canonical module path."""
    for marker in (".lora_A", ".lora_B", ".lora_embedding_A", ".lora_embedding_B"):
        if marker in key:
            return key.split(marker, 1)[0]
    if key.endswith(".weight"):
        return key[: -len(".weight")]
    return key


def inspect_adapter_targets(
    module_or_param_names: list[str] | tuple[str, ...],
    *,
    prefix_end_layer: int = QWEN4_SUFFIX_START,
) -> AdapterInventory:
    """Classify all modules modified by a LoRA adapter and detect prefix or routed-expert overlap."""
    modules = sorted({_normalize_adapter_module_name(k) for k in module_or_param_names})
    layers_seen: set[int] = set()
    qsa: list[str] = []
    gdn: list[str] = []
    shared_exp: list[str] = []
    routed_or_gate: list[str] = []
    other: list[str] = []

    for mod in modules:
        m = _LAYER_RE.search(mod)
        if m is not None:
            layers_seen.add(int(m.group(1)))
        else:
            other.append(mod)

        if ".experts." in mod or mod.endswith(".gate") or ".mlp.gate." in mod:
            routed_or_gate.append(mod)
        elif ".self_attn." in mod:
            qsa.append(mod)
        elif ".linear_attn." in mod:
            gdn.append(mod)
        elif ".mlp.shared_expert." in mod:
            shared_exp.append(mod)
        elif m is not None:
            other.append(mod)

    sorted_layers = tuple(sorted(layers_seen))
    prefix_layers = tuple(li for li in sorted_layers if li < prefix_end_layer)
    suffix_layers = tuple(li for li in sorted_layers if li >= prefix_end_layer)

    return AdapterInventory(
        prefix_end_layer=prefix_end_layer,
        total_modules=len(modules),
        modified_layers=sorted_layers,
        prefix_modified_layers=prefix_layers,
        suffix_modified_layers=suffix_layers,
        qsa_modules=tuple(qsa),
        gdn_modules=tuple(gdn),
        shared_expert_modules=tuple(shared_exp),
        routed_expert_or_gate_modules=tuple(routed_or_gate),
        other_modules=tuple(sorted(set(other))),
    )


def check_frozen_prefix_compatibility(
    inventory: AdapterInventory,
    boundary: BoundaryProvenance,
    *,
    adapter_base_revision: str,
    adapter_fingerprint: str,
) -> None:
    """Validate whether a cached `h15` boundary is mathematically valid for the given adapter.

    Rules:
      1. `boundary.model_revision` MUST equal `adapter_base_revision`.
      2. If the adapter modifies any layer `< boundary.prefix_end_layer` (or non-layer modules such
         as `embed_tokens` / `lm_head` outside suffix layers), the cached `h15` MUST have been
         captured using THAT exact `adapter_fingerprint` — reusing `"base"` `h15` is strictly
         forbidden (catches the HF all-depth Pi adapter trap).
      3. If `inventory.is_suffix_only` is True, `boundary.adapter_hash` may be `"base"` OR the
         same `adapter_fingerprint` (since lower layers L0..L15 are untouched).
    """
    boundary.validate()
    if boundary.model_revision != adapter_base_revision:
        raise ValueError(
            f"Incompatible cached prefix boundary: boundary revision {boundary.model_revision!r} "
            f"!= adapter base revision {adapter_base_revision!r}"
        )

    if inventory.prefix_modified_layers or inventory.other_modules:
        if boundary.adapter_hash != adapter_fingerprint:
            raise ValueError(
                f"Cannot reuse cached prefix boundary (adapter_hash={boundary.adapter_hash!r}) "
                f"with adapter {adapter_fingerprint!r} that modifies lower/global modules: "
                f"prefix_layers={inventory.prefix_modified_layers}, other={inventory.other_modules}. "
                "Capture h15 with this exact adapter or restrict the adapter to suffix layers >= "
                f"{boundary.prefix_end_layer}."
            )
    else:
        if boundary.adapter_hash not in ("base", adapter_fingerprint):
            raise ValueError(
                f"Suffix-only adapter {adapter_fingerprint!r} requires a cached prefix boundary "
                f"from 'base' or itself, got boundary adapter_hash={boundary.adapter_hash!r}"
            )


def build_diagnostic_lora_weights(
    base_weights: dict[str, torch.Tensor],
    *,
    r: int = 32,
    alpha: float = 64.0,
    mode: Literal["zero", "controlled_nonzero"] = "zero",
    target_rel_delta: float = 1e-3,
    seed: int = 42,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Construct deterministic FP32 `(lora_A, lora_B)` pairs for cross-engine diagnostics.

    Modes:
      - `"zero"`: Kaiming-uniform `A`, exact zeros `B` (`(alpha/r) * B @ A == 0`).
      - `"controlled_nonzero"`: scales `B` so `||(alpha/r) * B @ A||_F / ||W_0||_F == target_rel_delta`
        precisely in FP32 for each target matrix.
    """
    if r < 1:
        raise ValueError(f"LoRA rank r must be >= 1, got {r}")
    if alpha <= 0.0:
        raise ValueError(f"LoRA alpha must be > 0, got {alpha}")
    if mode not in ("zero", "controlled_nonzero"):
        raise ValueError(f"Unsupported diagnostic LoRA mode: {mode!r}")
    if mode == "controlled_nonzero" and target_rel_delta <= 0.0:
        raise ValueError(f"target_rel_delta must be > 0, got {target_rel_delta}")

    scale = float(alpha) / float(r)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for name in sorted(base_weights):
        w0 = base_weights[name]
        if w0.ndim != 2:
            raise ValueError(f"Expected 2D linear weight for {name!r}, got {tuple(w0.shape)}")
        out_features, in_features = int(w0.shape[0]), int(w0.shape[1])

        bound = 1.0 / math.sqrt(in_features)
        lora_a = torch.empty((r, in_features), dtype=torch.float32).uniform_(-bound, bound, generator=gen)
        if mode == "zero":
            lora_b = torch.zeros((out_features, r), dtype=torch.float32)
        else:
            lora_b = torch.empty((out_features, r), dtype=torch.float32).normal_(0.0, 1.0, generator=gen)
            raw_delta = (lora_b @ lora_a) * scale
            raw_norm = float(torch.linalg.norm(raw_delta).item())
            base_norm = float(torch.linalg.norm(w0.detach().cpu().to(torch.float32)).item())
            if base_norm == 0.0:
                raise ValueError(f"Cannot calibrate target_rel_delta against zero base weight {name!r}")
            lora_b = lora_b * ((target_rel_delta * base_norm) / max(raw_norm, 1e-30))
        out[name] = (lora_a.contiguous(), lora_b.contiguous())
    return out


def merge_lora_into_bf16_base(
    w0_bf16: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    *,
    r: int,
    alpha: float,
    module_name: str = "<unnamed>",
) -> tuple[torch.Tensor, MergeFidelityStats]:
    """Compute `BF16(FP32(W_0) + (alpha / r) * FP32(B) @ FP32(A))` without mutating `w0_bf16`.

    Returns `(w_merged_bf16, stats)` quantifying BF16 rounding loss on the realized update.
    """
    if w0_bf16.dtype != torch.bfloat16:
        raise ValueError(f"Expected immutable BF16 base weight, got {w0_bf16.dtype}")
    if w0_bf16.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("Expected 2D matrices for w0_bf16, lora_a, and lora_b")
    out_f, in_f = int(w0_bf16.shape[0]), int(w0_bf16.shape[1])
    if int(lora_a.shape[0]) != r or int(lora_a.shape[1]) != in_f:
        raise ValueError(f"Expected lora_a shape ({r}, {in_f}), got {tuple(lora_a.shape)}")
    if int(lora_b.shape[0]) != out_f or int(lora_b.shape[1]) != r:
        raise ValueError(f"Expected lora_b shape ({out_f}, {r}), got {tuple(lora_b.shape)}")

    scale = float(alpha) / float(r)
    w0_f32 = w0_bf16.detach().to(torch.float32)
    intended_delta = (lora_b.detach().to(torch.float32) @ lora_a.detach().to(torch.float32)) * scale
    w_merged_bf16 = (w0_f32 + intended_delta).to(torch.bfloat16).contiguous()
    realized_delta = w_merged_bf16.to(torch.float32) - w0_f32
    rounding_err = realized_delta - intended_delta

    intended_frob = float(torch.linalg.norm(intended_delta).item())
    realized_frob = float(torch.linalg.norm(realized_delta).item())
    err_frob = float(torch.linalg.norm(rounding_err).item())
    max_abs_err = float(rounding_err.abs().max().item())

    if intended_frob == 0.0:
        retained_ratio = 1.0 if realized_frob == 0.0 else 0.0
        zeroed_frac = 0.0
        cos = 1.0 if realized_frob == 0.0 else 0.0
    else:
        retained_ratio = realized_frob / intended_frob
        nz_intended = intended_delta != 0.0
        zeroed_frac = float(((realized_delta == 0.0) & nz_intended).to(torch.float64).sum().item() / max(int(nz_intended.sum().item()), 1))
        if realized_frob == 0.0:
            cos = 0.0
        else:
            dot = float(torch.sum(intended_delta.to(torch.float64) * realized_delta.to(torch.float64)).item())
            cos = max(-1.0, min(1.0, dot / (intended_frob * realized_frob)))

    stats = MergeFidelityStats(
        module_name=module_name,
        shape=(out_f, in_f),
        intended_delta_frob=intended_frob,
        realized_delta_frob=realized_frob,
        rounding_error_frob=err_frob,
        retained_energy_ratio=retained_ratio,
        zeroed_element_fraction=zeroed_frac,
        delta_cosine=cos,
        max_abs_rounding_error=max_abs_err,
    )
    return w_merged_bf16, stats


def compute_adapter_fingerprint(
    lora_state_dict: dict[str, torch.Tensor],
    *,
    r: int,
    alpha: float,
    base_model_revision: str,
) -> str:
    """Compute deterministic SHA-256 fingerprint over adapter hyperparams and raw tensor bytes."""
    h = hashlib.sha256()
    header = json.dumps(
        {"r": int(r), "alpha": float(alpha), "base_model_revision": str(base_model_revision)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    h.update(header)
    for name in sorted(lora_state_dict):
        t = lora_state_dict[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        # Convert BF16 safely via uint16 view since numpy does not natively support bfloat16.
        raw = t.view(torch.uint8).numpy().tobytes()
        h.update(raw)
    return h.hexdigest()
