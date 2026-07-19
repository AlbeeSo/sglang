# KVCache Sparsity Engine (KSE)

KSE is a **sidecar sparsity module** for sglang that provides pluggable KV Cache sparsity for models without native sparse attention.

Its core principle is **Metadata Rewriting**: instead of moving or copying any KV data, KSE rewrites the attention backend's index structures (`page_table`, `kv_indices`, `seq_lens`) just before each decode attention call, so the attention kernel only sees the selected KV entries. This design provides:

- **Zero-copy**: no KV Cache data is moved (MASK mode)
- **Backend-agnostic**: a `MetadataAdapter` abstraction handles each attention backend
- **CUDA Graph compatible**: only tensor *contents* are modified, not tensor shapes
- **Physical eviction**: EVICT mode frees GPU memory
- **CPU offload**: SwapInAdapter DMA's selected KV from CPU pinned memory per decode step (SWAP mode)

---

## Directory Structure

```
python/sglang/srt/layers/kse/
│
├── __init__.py              # Public API exports; auto-registers built-in policies and adapters
├── types.py                 # Core types: Granularity, Frequency, SelectionResult, RetentionPolicy, EvictionHint
├── config.py                # KSEConfig dataclass
├── base_policy.py           # Abstract base classes: SparsityPolicy, EvictionPolicy
├── base_adapter.py          # Abstract base class: MetadataAdapter
├── registry.py              # Registry + create_kse_controller factory
├── controller.py            # KSEController: central coordinator with lifecycle hooks
├── swap_in_adapter.py       # SwapInAdapter: CPU swap-in with pipeline DMA + CG compat
├── host_kv_manager.py       # HostKVManager: CPU pinned memory KV storage + slot allocator
│
├── policies/
│   ├── __init__.py          # Imports all built-in policies (triggers registration)
│   ├── quest.py             # Quest: Query-Aware, Page granularity, Per-Layer
│   ├── quest.md             # Quest documentation and feature support matrix
│   ├── chunkkv.py           # ChunkKV: Query-aware chunk compression, Page granularity
│   ├── chunkkv.md           # ChunkKV documentation and feature support matrix
│   ├── streaming_llm.py     # StreamingLLM: Fixed pattern, Token granularity
│   └── streaming_llm.md     # StreamingLLM documentation and feature support matrix
│
└── adapters/
    ├── __init__.py          # Imports all built-in adapters (triggers registration)
    ├── triton_adapter.py    # Triton backend (kv_indptr / kv_indices)
    ├── flashattention_adapter.py  # FlashAttention backend (page_table / cache_seqlens)
    └── flashinfer_adapter.py      # FlashInfer backend (in-place buffer overwrite)
```

---

## Quick Start: Enabling KSE via CLI

KSE is activated by passing `--enable-kse` when launching the sglang server. All other `--kse-*` flags are optional and have sensible defaults.

The KSE backend is derived automatically from `--attention-backend`, so you never need to configure it separately.

### Quest (Query-Aware Page Sparsity)

```bash
python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --attention-backend triton \
    --enable-kse \
    --kse-policy quest \
    --kse-page-size 32 \
    --kse-min-seq-len 2048 \
    --kse-token-budget-ratio 0.3 \
    --kse-num-recent-pages 4
```

### ChunkKV (Query-Aware Chunk Compression with Physical Eviction)

```bash
python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --attention-backend triton \
    --enable-kse \
    --kse-policy chunkkv \
    --kse-page-size 32 \
    --kse-token-budget-ratio 0.1 \
    --kse-num-recent-pages 4 \
    --kse-obs-window 32 \
    --kse-min-seq-len 2048 \
    --kse-start-layer 2 \
    --mem-fraction-static 0.80
```

### StreamingLLM (Sink + Sliding Window)

```bash
python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --attention-backend triton \
    --enable-kse \
    --kse-policy streaming_llm \
    --kse-min-seq-len 2048 \
    --kse-num-sink-tokens 4 \
    --kse-window-size 1024
```

### Quest with CPU Swap-in (100% GPU Memory Freed)

```bash
python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --attention-backend triton \
    --enable-kse \
    --kse-policy quest \
    --kse-page-size 32 \
    --kse-token-budget-ratio 0.3 \
    --kse-start-layer 0 --kse-dense-layers 2 \
    --kse-retention swap --kse-cg-score-interval 4 \
    --cuda-graph-max-bs 4 --mem-fraction-static 0.4 \
    --disable-radix-cache
```

---

## All KSE CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--enable-kse` | `False` | Enable the KVCache Sparsity Engine |
| `--kse-policy` | `quest` | Sparsity policy: `quest`, `chunkkv`, or `streaming_llm` |
| `--kse-page-size` | `64` | Sparse page size in tokens (page-granularity policies only) |
| `--kse-min-seq-len` | `2048` | Minimum sequence length before KSE activates |
| `--kse-start-layer` | `0` | First layer index (inclusive) to apply KSE |
| `--kse-end-layer` | `-1` | Last layer index (exclusive); `-1` means all layers |
| `--kse-token-budget-ratio` | `0.3` | *(Quest/ChunkKV)* Fraction of pages to retain per layer |
| `--kse-num-recent-pages` | `4` | *(Quest/ChunkKV)* Recent pages always included regardless of score |
| `--kse-obs-window` | `32` | *(ChunkKV)* Number of observation tokens from prefill end for Q_obs scoring |
| `--kse-num-sink-tokens` | `4` | *(StreamingLLM)* Number of initial sink tokens to keep |
| `--kse-window-size` | `1024` | *(StreamingLLM)* Sliding window size in tokens |
| `--kse-retention` | policy default | Override retention policy: `mask` (GPU, skip attention), `evict` (free GPU), `swap` (offload to CPU, DMA per step) |
| `--kse-dense-layers` | `0` | *(Swap-in)* First N layers use full attention (budget=1.0) via DMA |
| `--kse-cg-score-interval` | `1` | *(Quest+CG)* Steps between query refresh; >1 enables hybrid CG/non-CG |

---

## Retention Modes

KSE supports four retention modes that control what happens to unselected KV entries:

| Mode | Policy | Behavior | GPU Memory |
|------|--------|----------|------------|
| `MASK` | All | Rewrite metadata only; KV data stays in GPU pool | No savings |
| `EVICT` | ChunkKV, StreamingLLM | Free GPU slots (compact or drop); details in EvictionHint.compact | 86%+ freed |
| `SWAP` | Quest (swap-in) | All KV on CPU pinned memory; DMA selected KV per decode step | 100% freed |

The retention mode is determined by the policy and server configuration:
- ChunkKV uses `EVICT` (triggers EvictionHint pipeline with compact=True)
- StreamingLLM uses `EVICT` (triggers EvictionHint pipeline with compact=False)
- Quest uses `MASK` by default, or `SWAP` with `--kse-retention swap`

---

## Core Components

### `KSEConfig`

```python
@dataclass
class KSEConfig:
    policy_name: str       # e.g. "quest", "streaming_llm"
    backend_name: str      # auto-derived from attention_backend; e.g. "triton", "flashattention", "flashinfer"
    start_layer: int = 0
    end_layer: int = -1    # exclusive; -1 → all layers
    min_seq_len: int = 2048
    page_size: int = 64    # sparse page size in tokens
    dense_layers: int = 0  # first N layers use budget=1.0 (swap-in mode)
    policy_kwargs: dict    # policy-specific parameters
```

### `SparsityPolicy` (Abstract Base)

```
SparsityPolicy (ABC)
   granularity() → Granularity          # TOKEN or PAGE
   frequency()   → Frequency            # PER_REQUEST / PER_STEP / PER_LAYER
   select(query, layer_id, ...) → SelectionResult
   retention_policy() → RetentionPolicy # MASK, EVICT, SWAP
   eviction_candidates(...)             # generate EvictionHint for physical eviction
   on_prefill_complete(layer_id, ...)   # optional: build representations after prefill
   on_attention_complete(layer_id, ...) # optional: incremental update after decode
```

### `MetadataAdapter` (Abstract Base)

```
MetadataAdapter (ABC)
   save_dense_metadata(forward_metadata)   # snapshot original metadata
   apply(result, forward_metadata, ...)    # rewrite metadata with sparse selection
   restore_dense_metadata(forward_metadata)
```

### `SwapInAdapter` (extends MetadataAdapter)

```
SwapInAdapter
   apply(result, forward_metadata, ...)    # DMA selected KV from CPU → device buffer, rewrite CSR
   register_request(req_pool_idx, ...)     # allocate host slots for new request
   offload_prefill_kv(...)                 # D2H copy: all prefill KV → CPU pinned memory
   unregister_request(req_pool_idx)        # free host slots on request completion
```

### `KSEController`

The central coordinator. It is wired into 4 call-sites in the sglang forward path:

| sglang call-site | KSE hook |
|---|---|
| After extend (prefill) forward in `ModelRunner._forward_raw` | `controller.after_prefill(batch)` |
| Start of `ModelRunner.forward_decode` | `controller.before_forward(batch)` |
| Inside `AttentionBackend.forward` before decode kernel | `controller.before_attention(q, layer_id, batch, metadata)` |
| Inside `AttentionBackend.forward` after decode kernel | `controller.after_attention(layer_id, batch)` |

**Selection frequency caching**:
- `PER_REQUEST`: `select()` is called once after prefill; result is reused for the entire request
- `PER_STEP`: `select()` is called once per decode step; result is shared across all layers in that step
- `PER_LAYER`: `select()` is called independently for every layer

**Granularity compatibility rules** (validated at init):

| Policy granularity | Backend | Result |
|---|---|---|
| TOKEN | FlashInfer / Triton | ✅ allowed |
| PAGE | FlashInfer / Triton | ✅ allowed (pages expanded to tokens) |
| TOKEN | FlashAttention | ❌ error |
| PAGE | FlashAttention | ✅ allowed; `page_size` must be ≥ backend page size and an integer multiple |

---

## Built-in Policies

### Quest (`--kse-policy quest`)

**Paper**: Tang et al., *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*, ICML 2024

**How it works**: Maintains per-page key bounding boxes (min/max) for each physical KV page. At decode time, uses the current query to compute an upper-bound attention score for each page via the bounding box, then selects the top-scoring pages plus a fixed number of recent pages.

| Property | Value |
|---|---|
| Granularity | PAGE |
| Frequency | PER_LAYER |
| Retention | MASK (default) or SWAP (with `--kse-retention swap`) |

**Policy-specific parameters** (via `--kse-token-budget-ratio`, `--kse-num-recent-pages`):

| Parameter | Default | Description |
|---|---|---|
| `token_budget_ratio` | `0.3` | Fraction of pages to select per layer |
| `num_recent_pages` | `4` | Recent pages always included |

See [`policies/quest.md`](policies/quest.md) for the full feature support matrix and design details.

---

### ChunkKV (`--kse-policy chunkkv`)

**Paper**: Xu et al., *ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference*, 2025

**How it works**: Scores KV cache chunks using observation queries from the end of prefill (`Q_obs × K^T / sqrt(d)`, averaged across observation tokens and GQA heads, summed per chunk), then selects the top-k chunks. During decode, only selected chunks plus recent pages are visible — zero re-scoring overhead.

| Property | Value |
|---|---|
| Granularity | PAGE |
| Frequency | PER_STEP |
| Retention | EVICT (one-shot compression after prefill, 86% KV freed) |

**Policy-specific parameters** (via `--kse-token-budget-ratio`, `--kse-num-recent-pages`):

| Parameter | Default | Description |
|---|---|---|
| `token_budget_ratio` | `0.3` | Fraction of chunks to retain |
| `num_recent_pages` | `4` | Recent pages always included (covers newly decoded tokens) |

See [`policies/chunkkv.md`](policies/chunkkv.md) for the full feature support matrix and design details.

---

### StreamingLLM (`--kse-policy streaming_llm`)

**Paper**: Xiao et al., *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024

**How it works**: Retains a fixed number of "sink tokens" (initial tokens that absorb attention mass) and a sliding window of the most recent tokens. As new tokens arrive during decode, the window slides forward. Tokens outside the sink+window range are evicted.

| Property | Value |
|---|---|
| Granularity | TOKEN |
| Frequency | PER_STEP |
| Retention | EVICT (per-step eviction of oldest non-sink token, flat memory) |

**Policy-specific parameters** (via `--kse-num-sink-tokens`, `--kse-window-size`):

| Parameter | Default | Description |
|---|---|---|
| `num_sink_tokens` | `4` | Number of initial sink tokens to keep |
| `window_size` | `1024` | Sliding window size (most recent tokens to keep) |

See [`policies/streaming_llm.md`](policies/streaming_llm.md) for the full feature support matrix and design details.

---

## Algorithm Comparison

| | Quest | ChunkKV | StreamingLLM |
|---|---|---|---|
| **Granularity** | PAGE | PAGE | TOKEN |
| **Frequency** | PER_LAYER | PER_STEP | PER_STEP |
| **Scoring** | Per-layer bbox scoring each step | One-time Q_obs scoring at prefill | None (positional) |
| **Selection** | Per-layer (different pages per layer) | Uniform (same chunks all layers) | Uniform (same tokens all layers) |
| **Information loss** | Zero (re-selects every step) | Permanent (fixed after prefill) | Permanent (window slides, old tokens lost) |
| **Retention** | MASK or SWAP | EVICT | EVICT |
| **NIAH (9 pos)** | 9/9 | 9/9 | 0/9 |
| **PD support** | Not implemented | Supported | Not implemented |
| **Best for** | Long-context accuracy + CPU offload | Prefill compression with memory savings | Ultra-low-latency chat, no history recall |

---

## CPU Swap-in (P4)

CPU swap-in offloads all KV cache to CPU pinned memory and DMA's only the selected KV pages back to GPU per decode step. This frees 100% of GPU KV pool memory.

### Architecture

```
SwapInAdapter (extends MetadataAdapter)
├── HostKVManager: CPU pinned memory pool (k_buffer, v_buffer)
├── Device buffer: reserved slots in main KV pool for DMA targets (dual buffer)
└── Pipeline DMA: upfront bulk DMA for all layers on dma_stream with per-layer events
```

### Lifecycle

1. **Prefill**: Normal GPU prefill → async D2H copy all KV to CPU → free GPU slots
2. **Decode (per step)**: Quest selects pages → Pipeline DMA: H2D copy selected KV to device buffer → attention on device buffer → backup new token KV to CPU
3. **CG mode**: DMA + index computation in `replay_prepare()` before `graph.replay()`

### Key Parameters

- `--kse-retention swap`: Enable CPU offload
- `--kse-dense-layers N`: Layers 0..N-1 use budget=1.0 (DMA all tokens). Enables `--kse-start-layer 0` with full GPU pool reclamation.
- `--kse-cg-score-interval 4`: Required for CG compatibility (hybrid CG/non-CG)
- `--disable-radix-cache`: Required (radix cache incompatible with offloaded KV)
- `--mem-fraction-static 0.4`: Most KV on CPU; only device buffer needed on GPU

---

## Deployment Note: RadixCache Compatibility

EVICT and SWAP retention modes (ChunkKV default, StreamingLLM default, Quest swap-in) require `--disable-radix-cache`. This disables sglang's prefix sharing — requests with shared prefixes (system prompts, few-shot examples) will re-prefill independently.

**Trade-off**: Disabling RadixCache increases TTFT for shared-prefix workloads, but enables GPU memory savings (86-100% KV freed) which can support significantly higher concurrent request density. Evaluate based on your workload characteristics.

| Mode | RadixCache | Memory Savings | Best For |
|------|-----------|----------------|----------|
| Quest MASK | Compatible | None | Long-context decode acceleration (128K+) |
| ChunkKV MASK | Compatible | None | Moderate ITL improvement with prefix reuse |
| ChunkKV EVICT | Incompatible | 86% KV freed | Long-context QA, high-concurrency serving with unique prompts |
| StreamingLLM EVICT | Incompatible | Flat memory | Streaming chat without history recall |
| Quest SWAP | Incompatible | 100% GPU freed | Maximum memory efficiency (research, offline) |

**Guidance**:
- Prefix-heavy workloads (multi-turn chat with long system prompt): prefer MASK modes or evaluate TTFT trade-off carefully
- Unique-prompt or ultra-long-context workloads: EVICT modes provide clear memory and latency benefits
- Mixed workloads: consider running separate KSE and non-KSE instances

---

## Performance

Tested on Qwen3-32B-BF16, 4x H20, TP=4, page_size=32.

| Config | Backend | CG | ITL (8K) | NIAH | GPU Memory |
|--------|---------|-----|----------|------|------------|
| Baseline (no KSE) | Triton | Yes | 9.90ms | 9/9 | No savings |
| ChunkKV+eviction (b=0.1) | Triton | Yes | 8.85ms | 9/9 | 86% freed |
| ChunkKV+eviction (b=0.1) | fa3 | Yes | 9.30ms | 9/9 | 86% freed |
| ChunkKV+eviction (b=0.1) | FlashInfer | Yes | 12.22ms | 9/9 | 86% freed |
| Quest MASK (r=0.3, fusion) | Triton | Yes | 12.00ms | 9/9 | No savings |
| Quest swap-in+CG (start=0, dense=2) | Triton | Yes | 39.4ms | 9/9 | 100% freed |
| StreamingLLM+eviction | Triton | Yes | 9.72ms | 0/9 | Flat |

See [docs/analysis/kse_production_handbook.md](../../../docs/analysis/kse_production_handbook.md) for the full production handbook with parameter tuning guides and deployment constraints.

---

## Built-in Adapters

| `--kse-backend` | Class | Rewrites | Supported granularity |
|---|---|---|---|
| `triton` | `TritonAdapter` | `kv_indptr` / `kv_indices` (CSR, replaced) | TOKEN and PAGE |
| `flashattention` | `FlashAttentionAdapter` | `page_table` / `cache_seqlens_int32` (in-place) | PAGE only |
| `flashinfer` | `FlashInferAdapter` | `_kse_kv_indptr` / `_kse_kv_indices` (in-place overwrite) | TOKEN and PAGE |

---

## Data Flow

```
Prefill phase
    ModelRunner._forward_raw  (is_extend)
        └─► controller.after_prefill(batch)
                ├─ policy.on_prefill_complete(layer_id, ...)  [per layer]
                ├─ policy.select(...)                         [PER_REQUEST policies]
                ├─ [swap-in] offload_prefill_kv()             → D2H copy all KV to CPU
                └─ [eviction] _generate_eviction_hints()      → EvictionHint to scheduler

Decode phase  (per step)
    ModelRunner.forward_decode
        └─► controller.before_forward(batch)
                ├─ clear PER_STEP cache
                └─ [swap-in] prepare pipeline DMA on dma_stream

    Per-layer attention  (AttentionBackend.forward)
        ├─► controller.before_attention(q, layer_id, ...)
        │       ├─ adapter.save_dense_metadata(...)           [first layer only]
        │       ├─ policy.select(...)                         [PER_STEP / PER_LAYER]
        │       ├─ [swap-in] wait for DMA event, rewrite CSR to device buffer slots
        │       └─ adapter.apply(result, metadata, ...)       [rewrite metadata]
        │
        ├─  attention_kernel(q, sparse_metadata)
        │
        └─► controller.after_attention(layer_id, ...)
                ├─ policy.on_attention_complete(...)          [e.g. update bbox]
                └─ [swap-in] backup new token KV to CPU

Eviction pipeline  (scheduler side)
    ModelRunnerOutput.kse_eviction_hints
        → GenerationBatchResult → scheduler._pending_compactions
        → _process_pending_compactions():
            compact req_to_token, allocator.free(), stale-hint guard
```

---

## Programmatic Usage

If you need to create a `KSEController` directly (e.g., for testing or custom integration):

```python
import torch
from sglang.srt.layers.kse import KSEConfig, create_kse_controller

config = KSEConfig(
    policy_name="quest",
    backend_name="triton",
    page_size=64,
    min_seq_len=2048,
    policy_kwargs={
        "token_budget_ratio": 0.3,
        "num_recent_pages": 4,
    },
)

controller = create_kse_controller(
    config=config,
    req_to_token_pool=model_runner.req_to_token_pool,
    token_to_kv_pool=model_runner.token_to_kv_pool,
    device=torch.device("cuda"),
)
```

### Registering a Custom Policy

```python
from sglang.srt.layers.kse import register_policy
from sglang.srt.layers.kse.base_policy import SparsityPolicy
from sglang.srt.layers.kse.types import Frequency, Granularity, SelectionResult

@register_policy("my_policy")
class MyPolicy(SparsityPolicy):
    def __init__(self, config, device): ...
    def granularity(self) -> Granularity: return Granularity.TOKEN
    def frequency(self) -> Frequency: return Frequency.PER_STEP
    def select(self, query, layer_id, req_pool_indices,
               seq_lens, forward_batch, **kwargs) -> SelectionResult: ...
```

Once registered, use it with `--kse-policy my_policy`.

---

## Tests

Unit tests are in `test/srt/kse/`. All tests run on CPU without a GPU or sglang server:

```bash
# Run all KSE tests from the repo root
python test/srt/kse/run_all_kse_tests.py

# Run individual test files
python test/srt/kse/test_quest_policy.py
python test/srt/kse/test_streaming_llm_policy.py
python test/srt/kse/test_triton_adapter.py
python test/srt/kse/test_flashattention_adapter.py
```
