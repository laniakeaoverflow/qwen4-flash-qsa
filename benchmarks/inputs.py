"""Deterministic public WikiText-103 token builder and chunked synthetic QSA route generators.

Zero private data dependency; never materializes a T x T score matrix.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from engine.prefix import token_ids_sha256


def verify_file_sha256(path: Path, expected_hex: str) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest()
    if expected_hex and actual != expected_hex:
        raise ValueError(f"SHA-256 mismatch for {path}: got {actual}, expected {expected_hex}")
    return actual


def prepare_wikitext_sequences(
    *,
    model_repo: str,
    model_revision: str,
    tokenizer_subfolder: str,
    dataset_repo: str,
    dataset_revision: str,
    dataset_file: str,
    dataset_sha256: str,
    lengths: list[int],
    out_dir: Path,
) -> dict[str, Any]:
    """Deterministically build contiguous unpadded WikiText-103 token sequences for all target lengths."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = Path(
        hf_hub_download(
            repo_id=dataset_repo,
            filename=dataset_file,
            repo_type="dataset",
            revision=dataset_revision,
        )
    )
    actual_sha = verify_file_sha256(parquet_path, dataset_sha256)

    table = pq.read_table(parquet_path, columns=["text"])
    texts = [t for t in table["text"].to_pylist() if isinstance(t, str) and t.strip()]

    tok = AutoTokenizer.from_pretrained(
        model_repo,
        revision=model_revision,
        subfolder=tokenizer_subfolder,
        trust_remote_code=True,
    )

    max_len = max(int(L) for L in lengths)
    token_ids: list[int] = []
    rows_used = 0
    # Stream rows in physical Parquet order joined by a single newline until max_len is reached.
    buf_lines: list[str] = []
    for row_txt in texts:
        buf_lines.append(row_txt)
        rows_used += 1
        if len(buf_lines) >= 256:
            joined = "\n".join(buf_lines) + "\n"
            buf_lines.clear()
            token_ids.extend(tok.encode(joined, add_special_tokens=False))
            if len(token_ids) >= max_len:
                break
    if buf_lines and len(token_ids) < max_len:
        token_ids.extend(tok.encode("\n".join(buf_lines), add_special_tokens=False))

    if len(token_ids) < max_len:
        raise RuntimeError(f"WikiText shard produced only {len(token_ids):,} tokens < required {max_len:,}")

    manifest: dict[str, Any] = {
        "model_repo": model_repo,
        "model_revision": model_revision,
        "tokenizer_subfolder": tokenizer_subfolder,
        "dataset_repo": dataset_repo,
        "dataset_revision": dataset_revision,
        "dataset_file": dataset_file,
        "dataset_sha256": actual_sha,
        "rows_consumed": rows_used,
        "sequences": {},
    }
    for L in lengths:
        ids_t = torch.tensor(token_ids[:L], dtype=torch.int64)
        seq_sha = token_ids_sha256(ids_t)
        seq_path = out_dir / f"wikitext_T{L}.pt"
        torch.save({"input_ids": ids_t, "token_sha256": seq_sha, "length": int(L)}, seq_path)
        manifest["sequences"][str(L)] = {
            "path": str(seq_path),
            "length": int(L),
            "token_sha256": seq_sha,
        }

    (out_dir / "text_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def generate_synthetic_routes(
    seq_len: int,
    *,
    pattern: str = "controlled_rho",
    n_groups: int = 512,
    rho_banks: int = 12,
    zipf_exponent: float = 1.1,
    seed: int = 20261222,
    device: str | torch.device = "cpu",
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Chunked synthetic QSA route generator producing valid, unique, causal int32 `[T, n_groups]`.

    Patterns:
      - `"recent"`: contiguous most recent `n_groups` completed groups (high locality, rho_64 ~ 1.03)
      - `"uniform"`: uniform random completed causal groups (low locality)
      - `"zipf"`: recency-weighted Zipf historical groups (`exponent=1.1`)
      - `"controlled_rho"`: exact `rho_64 = rho_banks` using `rho_banks` disjoint 512-group banks
        assigned cyclically across queries whenever enough causal prefix exists.
    """
    if pattern not in ("recent", "uniform", "zipf", "controlled_rho"):
        raise ValueError(f"Unknown synthetic route pattern: {pattern!r}")
    rng = np.random.default_rng(seed)
    out = np.full((seq_len, n_groups), -1, dtype=np.int32)
    max_g_kv = seq_len // 4

    if pattern == "recent":
        for q in range(seq_len):
            cg = min((q + 1) // 4, max_g_kv)
            if cg <= 0:
                continue
            k = min(n_groups, cg)
            out[q, :k] = np.arange(cg - k, cg, dtype=np.int32)
        return torch.from_numpy(out).to(device)

    if pattern == "controlled_rho":
        r = max(1, int(rho_banks))
        for s in range(0, seq_len, chunk_rows):
            e = min(s + chunk_rows, seq_len)
            for q in range(s, e):
                cg = min((q + 1) // 4, max_g_kv)
                if cg <= 0:
                    continue
                if cg <= n_groups:
                    out[q, :cg] = np.arange(cg, dtype=np.int32)
                else:
                    # Select up to `r` disjoint banks of size `n_groups` within `[0, cg)`.
                    avail_banks = min(r, cg // n_groups)
                    bank_id = q % max(1, avail_banks)
                    # Anchor banks near the recency frontier so all 64 queries in a block cycle across `r` banks.
                    start_g = cg - (bank_id + 1) * n_groups
                    out[q, :] = np.arange(start_g, start_g + n_groups, dtype=np.int32)
        return torch.from_numpy(out).to(device)

    # Precompute Zipf sampling weights over group-age distances if needed (O(max_g_kv), never T x T).
    if pattern == "zipf" and max_g_kv > 0:
        ages = np.arange(1, max_g_kv + 1, dtype=np.float64)
        zipf_cdf = np.cumsum(ages ** (-zipf_exponent))
        zipf_cdf /= zipf_cdf[-1]
    else:
        zipf_cdf = None

    for q in range(seq_len):
        cg = min((q + 1) // 4, max_g_kv)
        if cg <= 0:
            continue
        if cg <= n_groups:
            out[q, :cg] = np.arange(cg, dtype=np.int32)
            continue
        if pattern == "uniform":
            out[q, :] = rng.choice(cg, size=n_groups, replace=False).astype(np.int32)
        else:
            # Fast rejection-free Zipf draw via oversampling + unique preservation
            assert zipf_cdf is not None
            max_cdf = float(zipf_cdf[cg - 1])
            picked: set[int] = set()
            while len(picked) < n_groups:
                need = n_groups - len(picked)
                u = rng.random(max(need * 2, 64)) * max_cdf
                ages_idx = np.searchsorted(zipf_cdf[:cg], u, side="left")
                g_ids = (cg - 1) - np.clip(ages_idx, 0, cg - 1)
                for g in g_ids:
                    picked.add(int(g))
                    if len(picked) == n_groups:
                        break
            out[q, :] = np.fromiter(picked, dtype=np.int32, count=n_groups)

    return torch.from_numpy(out).to(device)


def measure_rho_64(topg: torch.Tensor, *, block_q: int = 64, n_groups: int = 512) -> dict[str, Any]:
    """Compute exact 64-query union expansion ratio rho_64 = |union_{i in B} G_i| / n_groups
    across all fully populated 512-group rows.
    """
    arr = topg.detach().to("cpu").numpy()
    full_rows = np.where((arr >= 0).all(axis=1))[0]
    if len(full_rows) < block_q:
        return {"num_blocks": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0, "samples": []}

    ratios: list[float] = []
    start_row = int(full_rows[0])
    for s in range(start_row, arr.shape[0] - block_q + 1, block_q):
        blk = arr[s : s + block_q]
        valid = blk[blk >= 0]
        if valid.size == 0:
            continue
        uniq = np.unique(valid).size
        ratios.append(float(uniq) / float(n_groups))

    r_np = np.array(ratios, dtype=np.float64)
    return {
        "num_blocks": int(r_np.size),
        "mean": round(float(r_np.mean()), 3),
        "p50": round(float(np.percentile(r_np, 50)), 3),
        "p90": round(float(np.percentile(r_np, 90)), 3),
        "p99": round(float(np.percentile(r_np, 99)), 3),
        "max": round(float(r_np.max()), 3),
        "ecdf_quantiles": {
            str(q): round(float(np.percentile(r_np, q)), 3) for q in (0, 10, 25, 50, 75, 90, 95, 99, 100)
        },
    }
