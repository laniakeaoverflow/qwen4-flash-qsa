"""Versioned cross-engine trajectory contract for Qwen4-35B-A3B train-inference forensics.

Enforces strict invariants between rollout serving engines (e.g., vLLM / SGLang) and the
`qwen4-flash-qsa` trainer:
  1. Exact sampled `token_ids` and logical `positions` (no intermediate retokenization).
  2. Explicit next-token alignment: `behavior_logprobs[t]` is `log mu(token_ids[t] | token_ids[:t])`,
     so `response_mask[0]` is forbidden and `build_shifted_labels()` aligns 1-to-1 with
     `engine.loss.chunked_cross_entropy_and_dh` (`shift_y = labels[1:]`).
  3. Explicit next-token length accounting for serving-captured routes (`T - 1` when final sampled
     token was not re-prefilled vs `T` when full sequence was scored).
  4. Strict policy-identity checking (model revision, adapter fingerprint, execution config).
  5. Lossless persistence with SHA-256 manifest verification and `weights_only=True` tensor loading.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from .replay import (
    BoundaryProvenance,
    BoundaryState,
    QWEN4_MOE_TOP_K,
    QWEN4_NUM_EXPERTS,
    decode_moe_routes_uint8,
    decode_qsa_topg_uint16,
    encode_moe_routes_uint8,
    encode_qsa_topg_uint16,
    validate_boundary_h15,
)

SCHEMA_VERSION = "qwen4_trace_v1"
SUPPORTED_ENGINES = frozenset(
    {"vllm", "sglang", "trainer_r9", "hf_reference", "custom_reference"}
)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


@dataclass(frozen=True)
class PolicyIdentity:
    """Immutable provenance identity of the policy and execution path that generated or scored a trace."""

    model_repo: str
    model_revision: str
    adapter_hash: str
    engine_name: str
    engine_version: str
    policy_step: int = 0
    quant_config: dict[str, Any] = field(default_factory=dict)
    sampling_config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.model_repo or not self.model_repo.strip():
            raise ValueError("PolicyIdentity.model_repo must be non-empty")
        if not self.model_revision or not self.model_revision.strip():
            raise ValueError("PolicyIdentity.model_revision must be non-empty")
        if not self.adapter_hash or not self.adapter_hash.strip():
            raise ValueError("PolicyIdentity.adapter_hash must be non-empty (use 'base' for no adapter)")
        if self.engine_name not in SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported engine_name {self.engine_name!r}; expected one of {sorted(SUPPORTED_ENGINES)}"
            )
        if not self.engine_version or not self.engine_version.strip():
            raise ValueError("PolicyIdentity.engine_version must be non-empty")
        if not isinstance(self.policy_step, int) or isinstance(self.policy_step, bool) or self.policy_step < 0:
            raise ValueError(f"PolicyIdentity.policy_step must be a non-negative int, got {self.policy_step!r}")

    def matches_weights(self, other: PolicyIdentity) -> bool:
        """Return True iff both identities refer to the exact same model revision, adapter, and step."""
        return (
            self.model_repo == other.model_repo
            and self.model_revision == other.model_revision
            and self.adapter_hash == other.adapter_hash
            and self.policy_step == other.policy_step
        )

    def canonical_fingerprint(self) -> str:
        """SHA-256 digest of the complete canonical policy + execution configuration."""
        self.validate()
        return hashlib.sha256(_canonical_json_bytes(asdict(self))).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyIdentity:
        obj = cls(
            model_repo=str(data["model_repo"]),
            model_revision=str(data["model_revision"]),
            adapter_hash=str(data["adapter_hash"]),
            engine_name=str(data["engine_name"]),
            engine_version=str(data["engine_version"]),
            policy_step=int(data.get("policy_step", 0)),
            quant_config=dict(data.get("quant_config", {})),
            sampling_config=dict(data.get("sampling_config", {})),
        )
        obj.validate()
        return obj


@dataclass
class CrossEngineTrajectory:
    """Self-validating single-sequence trajectory container for cross-engine replay and forensics.

    Index convention (`T = len(token_ids)`):
      - `token_ids[t]` (`0 <= t < T`): exact token ID at logical position `positions[t]`.
      - `response_mask[t]`: `True` iff `token_ids[t]` is a supervised model-generated token.
        `response_mask[0]` MUST be `False` because token `0` has no causal prefix.
      - `behavior_logprobs[t]`: FP32 `log mu(token_ids[t] | token_ids[:t])`. Must be finite and
        `<= 1e-6` wherever `response_mask[t]` is `True`. Non-response slots may be `NaN`.
      - `qsa_routes[layer_idx]`: `[T_route, K]` `int32` (`-1` padding) or compact `uint16`
        (`0xFFFF` padding) logical group IDs, where `T_route in {T - 1, T}`.
      - `moe_routes[layer_idx]`: `[T_route, top_k]` `uint8` or `int64`/`int32` logical expert IDs
        in `[0, num_experts)`, where `T_route in {T - 1, T}` (reflecting that vLLM generation does
        not run a forward pass on the final sampled token `T - 1` unless explicitly re-scored).
      - `boundary_h15`: optional materialized four-stream residual state at L16 entry (`T_b in {T - 1, T}`).
    """

    trajectory_id: str
    prompt_id: str
    policy: PolicyIdentity
    token_ids: torch.Tensor
    positions: torch.Tensor
    response_mask: torch.Tensor
    behavior_logprobs: torch.Tensor
    schema_version: str = SCHEMA_VERSION
    qsa_routes: dict[int, torch.Tensor] | None = None
    moe_routes: dict[int, torch.Tensor] | None = None
    boundary_h15: BoundaryState | None = None
    num_experts: int = QWEN4_NUM_EXPERTS
    moe_top_k: int = QWEN4_MOE_TOP_K
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    @property
    def seq_len(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def n_response_tokens(self) -> int:
        return int(self.response_mask.sum().item())

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {self.schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        if not self.trajectory_id or not self.trajectory_id.strip():
            raise ValueError("trajectory_id must be non-empty")
        if not self.prompt_id or not self.prompt_id.strip():
            raise ValueError("prompt_id must be non-empty")
        self.policy.validate()

        if self.token_ids.ndim != 1:
            raise ValueError(f"Expected 1D token_ids [T], got {tuple(self.token_ids.shape)}")
        if self.token_ids.dtype != torch.int64:
            raise ValueError(f"token_ids must have dtype torch.int64, got {self.token_ids.dtype}")
        T = int(self.token_ids.shape[0])
        if T < 2:
            raise ValueError(f"Trajectory length T must be >= 2 for next-token scoring, got {T}")
        if bool((self.token_ids < 0).any().item()):
            raise ValueError("token_ids must be non-negative")

        if self.positions.shape != (T,) or self.positions.dtype != torch.int64:
            raise ValueError(
                f"Expected positions shape ({T},) int64, got {tuple(self.positions.shape)} {self.positions.dtype}"
            )
        if bool((self.positions < 0).any().item()):
            raise ValueError("positions must be non-negative")
        if bool((self.positions[1:] <= self.positions[:-1]).any().item()):
            raise ValueError("positions must be strictly increasing along the sequence")

        if self.response_mask.shape != (T,) or self.response_mask.dtype != torch.bool:
            raise ValueError(
                f"Expected response_mask shape ({T},) bool, got {tuple(self.response_mask.shape)} {self.response_mask.dtype}"
            )
        if bool(self.response_mask[0].item()):
            raise ValueError(
                "response_mask[0] must be False: token 0 has no causal prefix for next-token prediction"
            )

        if self.behavior_logprobs.shape != (T,) or self.behavior_logprobs.dtype != torch.float32:
            raise ValueError(
                f"Expected behavior_logprobs shape ({T},) float32, "
                f"got {tuple(self.behavior_logprobs.shape)} {self.behavior_logprobs.dtype}"
            )
        if self.n_response_tokens > 0:
            resp_lp = self.behavior_logprobs[self.response_mask]
            if not bool(torch.isfinite(resp_lp).all().item()):
                raise ValueError("behavior_logprobs contains NaN or Inf on supervised response positions")
            if bool((resp_lp > 1e-5).any().item()):
                bad_val = float(resp_lp.max().item())
                raise ValueError(
                    f"behavior_logprobs must be <= 0 on response positions, found max={bad_val:.6f}"
                )

        if self.qsa_routes is not None:
            q_offset = int(self.positions[0].item())
            for li, topg in self.qsa_routes.items():
                if not isinstance(li, int) or li < 0:
                    raise ValueError(f"QSA layer index must be a non-negative int, got {li!r}")
                if topg.ndim != 2:
                    raise ValueError(f"QSA route tensor for L{li} must be 2D [T_route, K], got {tuple(topg.shape)}")
                t_r = int(topg.shape[0])
                if t_r not in (T - 1, T):
                    raise ValueError(
                        f"QSA route length for L{li} must be T-1 ({T - 1}) or T ({T}), got {t_r}"
                    )
                if topg.dtype == torch.uint16:
                    decode_qsa_topg_uint16(topg, t_total=T, q_offset=q_offset, validate=True)
                elif topg.dtype == torch.int32:
                    from flash_qsa.validate import validate_topg_contract

                    validate_topg_contract(
                        topg.contiguous(), n_q=t_r, t_total=T, q_offset=q_offset, strict_indices=True
                    )
                else:
                    raise ValueError(
                        f"QSA route tensor for L{li} must be int32 or uint16, got {topg.dtype}"
                    )

        if self.moe_routes is not None:
            for li, routes in self.moe_routes.items():
                if not isinstance(li, int) or li < 0:
                    raise ValueError(f"MoE layer index must be a non-negative int, got {li!r}")
                if routes.ndim != 2:
                    raise ValueError(
                        f"MoE route tensor for L{li} must be 2D [T_route, top_k], got {tuple(routes.shape)}"
                    )
                t_r = int(routes.shape[0])
                if t_r not in (T - 1, T):
                    raise ValueError(
                        f"MoE route length for L{li} must be T-1 ({T - 1}) or T ({T}), got {t_r}"
                    )
                if routes.dtype == torch.uint8:
                    decode_moe_routes_uint8(routes, num_experts=self.num_experts, top_k=self.moe_top_k)
                elif routes.dtype in (torch.int32, torch.int64):
                    encode_moe_routes_uint8(routes, num_experts=self.num_experts, top_k=self.moe_top_k)
                else:
                    raise ValueError(
                        f"MoE route tensor for L{li} must be uint8, int32, or int64, got {routes.dtype}"
                    )

        if self.boundary_h15 is not None:
            validate_boundary_h15(self.boundary_h15, expected_seq_lens=(T - 1, T))
            prov = self.boundary_h15.provenance
            if prov.model_revision != self.policy.model_revision:
                raise ValueError(
                    f"boundary_h15 model_revision {prov.model_revision!r} != trajectory policy revision "
                    f"{self.policy.model_revision!r}"
                )

    def build_shifted_labels(self) -> torch.Tensor:
        """Build `[T]` int64 labels compatible with `engine.loss.chunked_cross_entropy_and_dh`.

        Inside `chunked_cross_entropy_and_dh`, `shift_y = labels[1:]` aligns `h_mixed[t - 1]` with
        target `labels[t] = token_ids[t]` for every `response_mask[t] == True`, and `-100` elsewhere.
        """
        labels = torch.full((self.seq_len,), -100, dtype=torch.int64, device=self.token_ids.device)
        labels[self.response_mask] = self.token_ids[self.response_mask]
        labels[0] = -100
        return labels

    def response_prediction_positions(self) -> torch.Tensor:
        """Return 1D indices `p = t - 1` of the forward positions that predict each supervised token `t`."""
        resp_tok_pos = self.response_mask.nonzero(as_tuple=False).squeeze(-1)
        return resp_tok_pos - 1

    def response_logprobs(self) -> torch.Tensor:
        """Return 1D FP32 vector of behavior log-probabilities on supervised response tokens."""
        return self.behavior_logprobs[self.response_mask]


def assert_trajectories_aligned(
    ref: CrossEngineTrajectory,
    cand: CrossEngineTrajectory,
    *,
    require_same_weights: bool = True,
) -> None:
    """Strictly verify that two traces (e.g. rollout vs trainer replay) align token-for-token."""
    ref.validate()
    cand.validate()

    if ref.prompt_id != cand.prompt_id:
        raise ValueError(f"prompt_id mismatch: {ref.prompt_id!r} vs {cand.prompt_id!r}")
    if ref.seq_len != cand.seq_len:
        raise ValueError(f"Sequence length mismatch: {ref.seq_len} vs {cand.seq_len}")
    if not bool(torch.equal(ref.token_ids.cpu(), cand.token_ids.cpu())):
        diff_idx = int((ref.token_ids.cpu() != cand.token_ids.cpu()).nonzero(as_tuple=False)[0].item())
        raise ValueError(
            f"token_ids mismatch at index {diff_idx}: "
            f"{int(ref.token_ids[diff_idx].item())} vs {int(cand.token_ids[diff_idx].item())}"
        )
    if not bool(torch.equal(ref.positions.cpu(), cand.positions.cpu())):
        raise ValueError("positions mismatch between aligned trajectories")
    if not bool(torch.equal(ref.response_mask.cpu(), cand.response_mask.cpu())):
        raise ValueError("response_mask mismatch between aligned trajectories")

    if require_same_weights and not ref.policy.matches_weights(cand.policy):
        raise ValueError(
            "Policy weight identity mismatch under require_same_weights=True: "
            f"ref=({ref.policy.model_repo}@{ref.policy.model_revision}, adapter={ref.policy.adapter_hash}, "
            f"step={ref.policy.policy_step}) vs "
            f"cand=({cand.policy.model_repo}@{cand.policy.model_revision}, adapter={cand.policy.adapter_hash}, "
            f"step={cand.policy.policy_step})"
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_trajectory(
    traj: CrossEngineTrajectory,
    out_dir: str | Path,
    *,
    compact_routes: bool = True,
) -> Path:
    """Save a validated trajectory losslessly as `manifest.json` + `tensors.pt` with SHA-256 checksum."""
    traj.validate()
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {
        "token_ids": traj.token_ids.detach().cpu().contiguous(),
        "positions": traj.positions.detach().cpu().contiguous(),
        "response_mask": traj.response_mask.detach().cpu().contiguous(),
        "behavior_logprobs": traj.behavior_logprobs.detach().cpu().contiguous(),
    }

    qsa_layers: list[int] = []
    qsa_dtypes: dict[str, str] = {}
    if traj.qsa_routes is not None:
        q_offset = int(traj.positions[0].item())
        for li in sorted(traj.qsa_routes):
            arr = traj.qsa_routes[li].detach().cpu().contiguous()
            if compact_routes and arr.dtype == torch.int32 and (traj.seq_len // 4) < 65535:
                arr = encode_qsa_topg_uint16(arr, t_total=traj.seq_len, q_offset=q_offset)
            tensors[f"qsa_route_L{li}"] = arr
            qsa_layers.append(li)
            qsa_dtypes[str(li)] = str(arr.dtype)

    moe_layers: list[int] = []
    if traj.moe_routes is not None:
        for li in sorted(traj.moe_routes):
            arr = traj.moe_routes[li].detach().cpu().contiguous()
            if compact_routes and arr.dtype != torch.uint8:
                arr = encode_moe_routes_uint8(arr, num_experts=traj.num_experts, top_k=traj.moe_top_k)
            tensors[f"moe_route_L{li}"] = arr
            moe_layers.append(li)

    boundary_meta: dict[str, Any] | None = None
    if traj.boundary_h15 is not None:
        tensors["boundary_h15"] = traj.boundary_h15.tensor.detach().cpu().contiguous()
        boundary_meta = traj.boundary_h15.provenance.to_dict()

    tensor_path = dest / "tensors.pt"
    torch.save(tensors, tensor_path)
    tensor_sha256 = _sha256_file(tensor_path)

    manifest = {
        "schema_version": traj.schema_version,
        "trajectory_id": traj.trajectory_id,
        "prompt_id": traj.prompt_id,
        "policy": traj.policy.to_dict(),
        "seq_len": traj.seq_len,
        "n_response_tokens": traj.n_response_tokens,
        "num_experts": traj.num_experts,
        "moe_top_k": traj.moe_top_k,
        "qsa_layers": qsa_layers,
        "qsa_dtypes": qsa_dtypes,
        "moe_layers": moe_layers,
        "boundary_h15_provenance": boundary_meta,
        "metadata": traj.metadata,
        "tensors_file": tensor_path.name,
        "tensors_sha256": tensor_sha256,
    }
    manifest_path = dest / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def load_trajectory(
    trace_dir: str | Path,
    *,
    decode_routes: bool = True,
    verify_checksum: bool = True,
) -> CrossEngineTrajectory:
    """Load and validate a saved trajectory, checking manifest version and tensor SHA-256."""
    src = Path(trace_dir)
    manifest_path = src / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing trajectory manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported trajectory schema_version {manifest.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )

    tensor_path = src / str(manifest["tensors_file"])
    if verify_checksum:
        actual_sha = _sha256_file(tensor_path)
        expected_sha = str(manifest["tensors_sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {tensor_path}: expected {expected_sha}, got {actual_sha}"
            )

    tensors: dict[str, torch.Tensor] = torch.load(tensor_path, map_location="cpu", weights_only=True)
    seq_len = int(manifest["seq_len"])
    positions = tensors["positions"]
    q_offset = int(positions[0].item())

    qsa_layers = [int(x) for x in manifest.get("qsa_layers", [])]
    qsa_routes: dict[int, torch.Tensor] | None = None
    if qsa_layers:
        qsa_routes = {}
        for li in qsa_layers:
            arr = tensors[f"qsa_route_L{li}"]
            if decode_routes and arr.dtype == torch.uint16:
                arr = decode_qsa_topg_uint16(arr, t_total=seq_len, q_offset=q_offset, validate=True)
            qsa_routes[li] = arr

    num_experts = int(manifest.get("num_experts", QWEN4_NUM_EXPERTS))
    moe_top_k = int(manifest.get("moe_top_k", QWEN4_MOE_TOP_K))
    moe_layers = [int(x) for x in manifest.get("moe_layers", [])]
    moe_routes: dict[int, torch.Tensor] | None = None
    if moe_layers:
        moe_routes = {}
        for li in moe_layers:
            arr = tensors[f"moe_route_L{li}"]
            if decode_routes and arr.dtype == torch.uint8:
                arr = decode_moe_routes_uint8(arr, num_experts=num_experts, top_k=moe_top_k)
            moe_routes[li] = arr

    boundary_h15: BoundaryState | None = None
    if manifest.get("boundary_h15_provenance") is not None:
        prov = BoundaryProvenance.from_dict(manifest["boundary_h15_provenance"])
        boundary_h15 = BoundaryState(tensor=tensors["boundary_h15"], provenance=prov)

    traj = CrossEngineTrajectory(
        schema_version=str(manifest["schema_version"]),
        trajectory_id=str(manifest["trajectory_id"]),
        prompt_id=str(manifest["prompt_id"]),
        policy=PolicyIdentity.from_dict(manifest["policy"]),
        token_ids=tensors["token_ids"],
        positions=positions,
        response_mask=tensors["response_mask"],
        behavior_logprobs=tensors["behavior_logprobs"],
        qsa_routes=qsa_routes,
        moe_routes=moe_routes,
        boundary_h15=boundary_h15,
        num_experts=num_experts,
        moe_top_k=moe_top_k,
        metadata=dict(manifest.get("metadata", {})),
    )
    return traj
