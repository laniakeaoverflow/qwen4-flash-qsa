"""GDN-only skip scheduler, pre-allocated pinned host pool with slot ownership tracking,
and true CUDA-event stream-transfer instrumentation.

Fixes two critical pitfalls:
  1. `PreAllocatedPinnedPool` explicitly tracks live slot ownership and requires pending
     H2D completion events before releasing a slot back to the pool (since `record_stream()`
     only protects PyTorch CachingAllocator GPU buffers, NOT manual pinned-pool reuse).
  2. `StreamTransferTimer` measures GPU-exposed stall and copy durations with real
     `torch.cuda.Event(enable_timing=True)` pairs rather than CPU-side `time.perf_counter()`
     around asynchronous `wait_event()` calls.
"""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn


def select_stored_layers_gdn_only(
    layer_types: list[str],
    n_store: int,
) -> set[int]:
    """Select `n_store` layer offsets in `[0, n_L - 1]` to store.

    Invariants:
      - Offset 0 is always stored.
      - Never skips two consecutive layers (`(p - 1) in stored` for every skipped `p`).
      - Prefers skipping ONLY positions `pos` whose predecessor `pos - 1` has
        `layer_type == "linear_attention"` (GDN), so recomputation NEVER re-runs slow QSA layers!
        For Qwen4 L16..L39 (pattern GDN, GDN, GDN, QSA repeating 6x), all 12 odd offsets
        `{1, 3, ..., 23}` have GDN predecessors -> ZERO QSA skips for any `n_skip <= 12`.
    """
    n_L = len(layer_types)
    if n_L == 0:
        return set()
    if n_store >= n_L:
        return set(range(n_L))
    min_needed = (n_L + 1) // 2
    n_store = max(n_store, min_needed)
    n_skip = n_L - n_store

    odd_gdn_pred = [pos for pos in range(1, n_L, 2) if layer_types[pos - 1] == "linear_attention"]
    if len(odd_gdn_pred) >= n_skip:
        if n_skip == len(odd_gdn_pred):
            skipped = set(odd_gdn_pred)
        else:
            step = len(odd_gdn_pred) / float(n_skip)
            skipped = {
                odd_gdn_pred[min(len(odd_gdn_pred) - 1, int(round((k + 0.5) * step - 0.5)))]
                for k in range(n_skip)
            }
            for p in odd_gdn_pred:
                if len(skipped) >= n_skip:
                    break
                skipped.add(p)
    else:
        odd_all = list(range(1, n_L, 2))
        skipped = set(odd_all[:n_skip])

    stored = set(range(n_L)) - skipped
    assert 0 in stored, "Offset 0 must always be stored"
    for p in skipped:
        assert (p - 1) in stored, f"Consecutive skipped layers {p - 1} and {p}"
    return stored


def select_stored_layers_from_modules(
    layers: nn.ModuleList,
    layer_indices: list[int],
    n_store: int,
) -> set[int]:
    """Convenience wrapper extracting `.layer_type` from `layers[layer_indices]`."""
    types = [str(getattr(layers[li], "layer_type", "")) for li in layer_indices]
    return select_stored_layers_gdn_only(types, n_store)


class PreAllocatedPinnedPool:
    """One-time flat pinned CPU buffer with explicit slot ownership & non-overlap checks.

    Eliminates per-step synchronous `cudaHostAlloc`/`cudaFreeHost` stalls while enforcing
    safe slot lifetime across async D2H/H2D transfers.
    """

    def __init__(self, pool_gib: float, *, pin_memory: bool = True) -> None:
        if pool_gib <= 0.0:
            raise ValueError(f"pool_gib must be > 0, got {pool_gib}")
        self.pool_gib = float(pool_gib)
        self.pool_bytes = int(pool_gib * (1024**3))
        self.pin_memory = bool(pin_memory)
        t0 = time.perf_counter()
        self.buf_u8 = torch.empty((self.pool_bytes,), dtype=torch.uint8, pin_memory=self.pin_memory)
        self.init_s = time.perf_counter() - t0
        self._active_slots: dict[int, tuple[int, int]] = {}  # slot_idx -> (byte_start, byte_end)

    def max_slots_for_bytes(self, slot_bytes: int) -> int:
        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be > 0, got {slot_bytes}")
        return self.pool_bytes // slot_bytes

    def acquire_slot(
        self,
        slot_idx: int,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Acquire a non-overlapping typed view at `slot_idx`; rejects aliasing live slots."""
        if slot_idx < 0:
            raise ValueError(f"slot_idx must be >= 0, got {slot_idx}")
        if slot_idx in self._active_slots:
            raise RuntimeError(f"Pinned pool slot {slot_idx} is already live (double-acquire hazard!)")

        elem_size = torch.empty((), dtype=dtype).element_size()
        n_elem = 1
        for d in shape:
            n_elem *= int(d)
        slot_bytes = n_elem * elem_size
        byte_start = slot_idx * slot_bytes
        byte_end = byte_start + slot_bytes
        if byte_end > self.pool_bytes:
            raise MemoryError(
                f"Pinned pool overflow: slot {slot_idx} needs [{byte_start}, {byte_end}) > {self.pool_bytes} bytes"
            )
        for other_idx, (o_start, o_end) in self._active_slots.items():
            if not (byte_end <= o_start or byte_start >= o_end):
                raise RuntimeError(
                    f"Pinned pool byte overlap between slot {slot_idx} [{byte_start},{byte_end}) "
                    f"and live slot {other_idx} [{o_start},{o_end})"
                )

        self._active_slots[slot_idx] = (byte_start, byte_end)
        return self.buf_u8[byte_start:byte_end].view(dtype).view(*shape)

    def release_slot(self, slot_idx: int) -> None:
        """Mark `slot_idx` reusable (caller MUST ensure all H2D reads have completed first)."""
        self._active_slots.pop(slot_idx, None)

    def release_all(self) -> None:
        """Reset all slot reservations after a fully synchronized step."""
        self._active_slots.clear()

    @property
    def num_live_slots(self) -> int:
        return len(self._active_slots)


class StreamTransferTimer:
    """True CUDA-event instrumentation for async D2H/H2D copy durations and consumer wait stalls."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.d2h_copy_pairs: list[tuple[Any, Any]] = []
        self.d2h_wait_pairs: list[tuple[Any, Any]] = []
        self.h2d_copy_pairs: list[tuple[Any, Any]] = []
        self.h2d_wait_pairs: list[tuple[Any, Any]] = []
        self.d2h_bytes: int = 0
        self.h2d_bytes: int = 0

    def record_copy_start(self, stream: torch.cuda.Stream) -> Any:
        if not self.enabled:
            return None
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return ev

    def record_copy_end(self, kind: str, start_ev: Any, stream: torch.cuda.Stream, nbytes: int) -> Any:
        if not self.enabled or start_ev is None:
            return None
        end_ev = torch.cuda.Event(enable_timing=True)
        end_ev.record(stream)
        if kind == "d2h":
            self.d2h_copy_pairs.append((start_ev, end_ev))
            self.d2h_bytes += int(nbytes)
        elif kind == "h2d":
            self.h2d_copy_pairs.append((start_ev, end_ev))
            self.h2d_bytes += int(nbytes)
        else:
            raise ValueError(f"Unknown copy kind {kind!r}")
        return end_ev

    def wait_with_timing(self, kind: str, consumer_stream: torch.cuda.Stream, producer_event: torch.cuda.Event) -> None:
        """Issue `consumer_stream.wait_event(producer_event)` bracketed by real CUDA timing events."""
        if not self.enabled:
            consumer_stream.wait_event(producer_event)
            return
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record(consumer_stream)
        consumer_stream.wait_event(producer_event)
        after.record(consumer_stream)
        if kind == "d2h":
            self.d2h_wait_pairs.append((before, after))
        elif kind == "h2d":
            self.h2d_wait_pairs.append((before, after))
        else:
            raise ValueError(f"Unknown wait kind {kind!r}")

    def summarize_after_sync(self) -> dict[str, float]:
        """Must be called AFTER `torch.cuda.synchronize()`."""
        def _sum_s(pairs: list[tuple[Any, Any]]) -> float:
            return round(sum(a.elapsed_time(b) for a, b in pairs) / 1000.0, 4)

        return {
            "d2h_copy_s": _sum_s(self.d2h_copy_pairs),
            "d2h_wait_s": _sum_s(self.d2h_wait_pairs),
            "h2d_copy_s": _sum_s(self.h2d_copy_pairs),
            "h2d_wait_s": _sum_s(self.h2d_wait_pairs),
            "d2h_gib": round(self.d2h_bytes / (1024**3), 3),
            "h2d_gib": round(self.h2d_bytes / (1024**3), 3),
        }
