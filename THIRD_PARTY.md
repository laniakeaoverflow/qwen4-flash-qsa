# Third-Party Notices and Attribution

Original code in `qwen4-flash-qsa` is licensed under the Apache License, Version 2.0 (`LICENSE`).
This repository does **not** redistribute model weights, dataset files, or copied upstream modeling files; all upstream assets are fetched at runtime from their pinned public sources.

| Component | Upstream Source | Pinned Version / Revision | License | Usage |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | `https://huggingface.co/Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | Apache-2.0 | Model weights & config loaded via `huggingface_hub` / `transformers` |
| **WikiText-103** | `https://huggingface.co/datasets/Salesforce/wikitext` | `b08601e04326c79dfdd32d625aee71d232d685c3` (`train-00000-of-00002.parquet`) | CC BY-SA 3.0 | Public text corpus for deterministic long-context benchmarks |
| **Hugging Face Transformers** | `https://github.com/huggingface/transformers` | `5.27.0` | Apache-2.0 | Upstream `Qwen4MoeForConditionalGeneration` architecture & modules |
| **Hugging Face PEFT** | `https://github.com/huggingface/peft` | `0.22.0` | Apache-2.0 | LoRA module injection (`LoraConfig`, `get_peft_model`) |
| **Flash Linear Attention (`fla-core`)** | `https://github.com/fla-org/flash-linear-attention` | `0.6.1` | MIT | `chunk_gated_delta_rule` Triton kernel for Gated DeltaNet layers |
| **PyTorch** | `https://github.com/pytorch/pytorch` | `2.14.0+cu132` | BSD-3-Clause | Tensor runtime, autograd, `torch._grouped_mm`, SDPA baselines |
| **Triton** | `https://github.com/triton-lang/triton` | `3.8.0` | MIT | GPU kernel compiler for `flash_qsa/triton_flash_qsa.py` |
| **Accelerate** | `https://github.com/huggingface/accelerate` | `1.16.0` | Apache-2.0 | Hook cleanup during separate-process prefix loading |

### Related Upstream Projects (Cited, Not Bundled)
- **NVIDIA NeMo AutoModel** (`fa4_qsa`): distributed multi-GPU Qwen4 training with FlashAttention-4 QSA kernels (Apache-2.0).
- **Unsloth**: local quantized/GGUF Qwen4 fine-tuning workflows (Apache-2.0 / LGPL-3.0).
