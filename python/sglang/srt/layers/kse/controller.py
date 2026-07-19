"""Central coordinator for the KVCache Sparsity Engine."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.layers.kse.base_adapter import MetadataAdapter
from sglang.srt.layers.kse.base_policy import SparsityPolicy
from sglang.srt.layers.kse.config import KSEConfig
from sglang.srt.layers.kse.types import (
    EvictionHint,
    Frequency,
    Granularity,
    RetentionPolicy,
    SelectionResult,
)

try:
    from sglang.srt.layers.attention.utils import quest_csr_fill_triton
except ImportError:
    quest_csr_fill_triton = None

try:
    import triton

    from sglang.srt.layers.attention.utils import chunkkv_fa3_fill_triton
except ImportError:
    chunkkv_fa3_fill_triton = None

try:
    from sglang.srt.layers.attention.utils import quest_fa3_fill_triton
except ImportError:
    quest_fa3_fill_triton = None

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_BACKEND_GRANULARITY = {
    "flashinfer": Granularity.TOKEN,
    "triton": Granularity.TOKEN,
    "flashattention": Granularity.PAGE,
}

_BACKEND_PAGE_SIZE = {
    "flashattention": 256,
}


def _get_backend_granularity(backend_name: str) -> Granularity:
    return _BACKEND_GRANULARITY.get(backend_name, Granularity.TOKEN)


def _get_backend_page_size(backend_name: str) -> int:
    return _BACKEND_PAGE_SIZE.get(backend_name, 1)


class KSEController:
    """Orchestrates sparsity policy, metadata adapter, and selection.

    KSE operates purely via **metadata rewriting** — it never physically
    modifies the KV cache or the allocator.  The ``select()`` mask produced
    each step determines which KV entries the attention kernel sees.

    Physical eviction (compacting ``req_to_token`` and calling
    ``allocator.free()``) is intentionally **not** performed here because
    the scheduler's ``Req.kv_committed_len`` bookkeeping is not accessible
    from the model-runner side.  Freeing slots without updating
    ``kv_committed_len`` causes double-frees when the request finishes.

    Integration points (4 call-sites in sglang):
        1. After extend forward in ``ModelRunner._forward_raw``
           → ``controller.after_prefill()``
        2. Start of ``ModelRunner.forward_decode()``
           → ``controller.before_forward()``
        3. ``AttentionBackend.forward()`` before decode kernel
           → ``controller.before_attention()``
        4. ``AttentionBackend.forward()`` after decode kernel
           → ``controller.after_attention()``
    """

    def __init__(
        self,
        policy: SparsityPolicy,
        adapter: MetadataAdapter,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool: KVCache,
        config: KSEConfig,
    ):
        self.policy = policy
        self.adapter = adapter
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool = token_to_kv_pool
        self.config = config

        self._validate_granularity_compatibility(
            policy, config.backend_name, config
        )
        self._validate_partial_layer_eviction(policy, config, token_to_kv_pool)

        self._pending_eviction_hints: list = []

        # Swap-in mode (P4)
        self.swap_in_mode: bool = False
        self.swap_in_adapter = None

        self._cached_result: Optional[SelectionResult] = None
        self._cached_step: int = -1
        self._metadata_saved: bool = False

        # Phase 2: Query caching for PER_LAYER batch pre-computation
        self._cached_queries: dict = {}
        self._has_cached_queries: bool = False
        self._precomputed_results: dict = {}
        self._precomputed_metadata: dict = {}
        self._step_precomputed: bool = False
        self._batch_layer_ids: list = []
        self._end_layer: int = -1

        # P1: Score-caching — skip page re-scoring for N CG steps
        self._cg_score_interval: int = config.policy_kwargs.get(
            "cg_score_interval", 1
        )
        self._cg_step_counter: int = 0
        self._cached_cg_selections: Optional[dict] = None
        self._cached_cg_stacked: Optional[tuple] = None
        self._cg_page_diff_sum: float = 0.0
        self._cg_page_diff_count: int = 0

        # Quest fusion: precomputed CG bounds
        self._max_pages_cg: int = 0
        self._max_budget_cg: int = 0
        self._cg_bounds_initialized: bool = False
        self._cached_queries_gqa: Optional[torch.Tensor] = None

        # Q_obs capture for policies that need extend queries (e.g. ChunkKV)
        self._capture_q_obs: bool = hasattr(policy, "capture_extend_query")

        self._log_memory_estimate()

    def _log_memory_estimate(self):
        """Log estimated GPU memory usage for KSE buffers."""
        page_size = self.config.page_size
        budget_ratio = self.config.policy_kwargs.get("token_budget_ratio", 0.3)
        retention = self.policy.retention_policy()

        if self.config.policy_name in ("chunkkv", "streaming_llm"):
            logger.info(
                "KSE memory estimate: %s with budget_ratio=%.2f, page_size=%d, "
                "retention=%s. CG buffer minimal (selection is fixed after prefill).",
                self.config.policy_name, budget_ratio, page_size, retention.value,
            )
            return

        max_context_len = self.req_to_token_pool.max_context_len
        num_layers = self.token_to_kv_pool.layer_num
        assumed_max_bs = 16
        num_recent = self.config.policy_kwargs.get("num_recent_pages", 4)
        max_pages = max_context_len // page_size
        max_sparse = min(
            (int(budget_ratio * max_pages) + num_recent + 1) * page_size,
            max_context_len,
        )
        per_layer_size = assumed_max_bs * max_sparse
        total_bytes = per_layer_size * num_layers * 8
        total_mb = total_bytes / 1024 / 1024

        logger.info(
            "KSE CG buffer estimate (approx): ~%.0f MB "
            "(num_layers=%d × max_sparse_tokens=%d × max_bs=%d × 8B), "
            "retention=%s. Exact size logged at CUDA Graph capture.",
            total_mb, num_layers, max_sparse, assumed_max_bs, retention.value,
        )

    # ---- Swap-in initialization ------------------------------------------

    def init_swap_in(self, host_kv_manager, device_buffer_slots, allocator) -> None:
        """Enable CPU swap-in mode.  Called from model_runner after pool init."""
        from sglang.srt.layers.kse.swap_in_adapter import SwapInAdapter

        self.swap_in_adapter = SwapInAdapter(
            config=self.config,
            device=device_buffer_slots.device,
            host_kv_manager=host_kv_manager,
            device_pool=self.token_to_kv_pool,
            device_buffer_slots=device_buffer_slots,
            req_to_token_pool=self.req_to_token_pool,
            kv_pool_allocator=allocator,
        )
        self._swap_in_allocator = allocator
        self.swap_in_mode = True
        self.adapter = self.swap_in_adapter
        logger.info("KSE swap-in mode enabled (device buffer: %d slots)",
                     device_buffer_slots.shape[0])

    # ---- Hook: request lifecycle ----------------------------------------

    def on_request_begin(self, req) -> None:
        self.policy.on_request_begin(req)

    def on_request_end(self, req) -> None:
        self.policy.on_request_end(req)
        if self.swap_in_mode and req.req_pool_idx is not None:
            if req.req_pool_idx in self.swap_in_adapter._host_seq_lens:
                offloaded = self.swap_in_adapter._offloaded_prefill_len.get(
                    req.req_pool_idx, 0
                )
                if offloaded > 0 and req.kv_committed_len > offloaded:
                    decode_len = req.kv_committed_len - offloaded
                    self.req_to_token_pool.req_to_token[
                        req.req_pool_idx, :decode_len
                    ] = self.req_to_token_pool.req_to_token[
                        req.req_pool_idx, offloaded:req.kv_committed_len
                    ].clone()
                    req.kv_committed_len = decode_len
                    req.kv_allocated_len = decode_len
                elif offloaded > 0:
                    req.kv_committed_len = 0
                    req.kv_allocated_len = 0
                self.swap_in_adapter.unregister_request(req.req_pool_idx)
        self._has_cached_queries = False
        self._cached_queries.clear()
        self._cached_cg_selections = None
        self._cached_cg_stacked = None
        self._cg_step_counter = 0

    # ---- Hook: after prefill --------------------------------------------

    def after_prefill(self, forward_batch: ForwardBatch) -> None:
        """Build representations after prefill (e.g. bounding boxes for Quest)."""
        end_layer = (
            self.config.end_layer
            if self.config.end_layer > 0
            else self.token_to_kv_pool.layer_num
        )
        for layer_id in range(self.config.start_layer, end_layer):
            k_buf = self.token_to_kv_pool.get_key_buffer(layer_id)
            v_buf = self.token_to_kv_pool.get_value_buffer(layer_id)
            self.policy.on_prefill_complete(
                layer_id,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                k_buf,
                v_buf,
                forward_batch,
            )

        if self.policy.frequency() == Frequency.PER_REQUEST:
            self._cached_result = self.policy.select(
                query=None,
                layer_id=-1,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_batch=forward_batch,
            )

        if self.swap_in_mode:
            keep_count = 64
            bs = forward_batch.seq_lens.shape[0]
            for i in range(bs):
                req_pool_idx = int(forward_batch.req_pool_indices[i].item())
                seq_len = int(forward_batch.seq_lens[i].item())
                if seq_len <= keep_count:
                    continue
                self.swap_in_adapter.register_request(req_pool_idx, max(seq_len * 2, 8192))
                self.swap_in_adapter.offload_prefill_kv(
                    req_pool_idx, seq_len
                )

    def get_page_diff_stats(self) -> tuple:
        """Return (avg_page_diff_ratio, count) for score-caching diagnostics."""
        if self._cg_page_diff_count == 0:
            return 0.0, 0
        return (
            self._cg_page_diff_sum / self._cg_page_diff_count,
            self._cg_page_diff_count,
        )

    def capture_extend_query(
        self, layer_id: int, q: torch.Tensor, forward_batch: "ForwardBatch"
    ) -> None:
        """Delegate Q_obs capture to the policy (called from extend path)."""
        self.policy.capture_extend_query(layer_id, q, forward_batch)

    def has_cached_queries_for_cg(self) -> bool:
        """Return True if cached queries are available for CG replay."""
        if getattr(self.policy, "supports_cuda_graph", True) is False:
            return False
        if self.policy.frequency() != Frequency.PER_LAYER:
            return True
        return self._has_cached_queries and bool(self._cached_queries)

    def needs_query_refresh(self) -> bool:
        """Return True when Quest needs a non-CG step to refresh cached queries."""
        if self.policy.frequency() != Frequency.PER_LAYER:
            return False
        if not self._has_cached_queries:
            return False
        return self._cg_step_counter % self._cg_score_interval == 0

    # ---- Hook: before decode forward ------------------------------------

    def _init_layer_ids(self):
        """Initialize layer ID list (called lazily or at CG init time)."""
        if self._end_layer < 0:
            self._end_layer = (
                self.config.end_layer
                if self.config.end_layer > 0
                else self.token_to_kv_pool.layer_num
            )
            self._batch_layer_ids = list(
                range(self.config.start_layer, self._end_layer)
            )

    def _init_cg_bounds(self, max_context_len: int) -> None:
        """Precompute CG-time bounds to eliminate .item() syncs."""
        if self._cg_bounds_initialized:
            return
        page_size = self.config.page_size
        budget_ratio = self.config.policy_kwargs.get("token_budget_ratio", 0.3)
        num_recent = self.config.policy_kwargs.get("num_recent_pages", 4)
        self._max_pages_cg = (max_context_len + page_size - 1) // page_size
        max_ratio = max(budget_ratio, 1.0 if self.config.dense_layers > 0 else budget_ratio)
        budget = min(
            int(self._max_pages_cg * max_ratio) + 1,
            self._max_pages_cg,
        )
        self._max_budget_cg = budget + num_recent
        self._cg_bounds_initialized = True

    def before_forward(self, forward_batch: ForwardBatch) -> None:
        """Reset per-step caches at the start of each decode step."""
        if self.policy.frequency() == Frequency.PER_STEP:
            self._cached_result = None
        self._metadata_saved = False
        self._step_precomputed = False
        self._precomputed_results.clear()
        self._precomputed_metadata.clear()

        self._init_layer_ids()

        if self._has_cached_queries and self._cached_queries:
            first_cached = next(iter(self._cached_queries.values()))
            if first_cached.shape[0] != forward_batch.seq_lens.shape[0]:
                self._has_cached_queries = False
                self._cached_queries.clear()
                self._cached_cg_selections = None
                self._cached_cg_stacked = None
                self._cg_step_counter = 0

    # ---- Hook: before each layer's attention ----------------------------

    def before_attention(
        self,
        query: torch.Tensor,
        layer_id: int,
        forward_batch: ForwardBatch,
        forward_metadata: Any,
    ) -> Any:
        """Rewrite metadata for sparse attention; return (possibly modified) metadata."""
        if not self._should_apply(layer_id, forward_batch):
            if self._metadata_saved:
                self.adapter.restore_dense_metadata(forward_metadata)
            return forward_metadata

        if not self._metadata_saved:
            self.adapter.save_dense_metadata(forward_metadata)
            self._metadata_saved = True

        # Cache current query for next step's batch pre-computation
        self._cached_queries[layer_id] = query.detach()

        # PER_LAYER batch mode: compute all layers at once on first call
        if (
            self.policy.frequency() == Frequency.PER_LAYER
            and self._has_cached_queries
            and hasattr(self.policy, "select_all_layers")
        ):
            if not self._step_precomputed:
                self._batch_precompute(forward_batch, forward_metadata)
            # Swap-in pipeline: per-layer DMA with prefetch overlap
            if self.swap_in_mode and self.swap_in_adapter._pipeline_active:
                return self.swap_in_adapter.pipeline_apply(
                    layer_id, forward_metadata, forward_batch
                )
            if layer_id in self._precomputed_kv:
                kv_indptr, kv_indices = self._precomputed_kv[layer_id]
                forward_metadata.kv_indptr = kv_indptr
                forward_metadata.kv_indices = kv_indices
                return forward_metadata

        result = self._get_selection(query, layer_id, forward_batch)
        if layer_id == self.config.start_layer and self.swap_in_mode:
            logger.debug(
                "KSE.before_attention: adapter.apply (layer=%d bs=%d sparse=%s)",
                layer_id, result.selected_indices.shape[0],
                result.sparse_mask.tolist() if result.sparse_mask is not None else None,
            )
        return self.adapter.apply(result, forward_metadata, forward_batch, layer_id)

    # ---- Hook: after each layer's attention -----------------------------

    def after_attention(
        self,
        layer_id: int,
        forward_batch: ForwardBatch,
    ) -> None:
        """Incrementally update policy state after attention."""
        if not forward_batch.forward_mode.is_decode():
            return

        # Batch mode: defer bounding box updates to last layer
        if (
            self._step_precomputed
            and hasattr(self.policy, "on_all_layers_complete")
        ):
            if layer_id == self._batch_layer_ids[-1]:
                self.policy.on_all_layers_complete(
                    self._batch_layer_ids,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch,
                    self.token_to_kv_pool,
                )
                self._has_cached_queries = True
                self._cg_step_counter += 1
                self._cached_cg_stacked = None
                if self.swap_in_mode and self.swap_in_adapter._pipeline_active:
                    self.swap_in_adapter.end_pipeline()
            self._backup_new_token_if_swap_in(layer_id, forward_batch)
            return

        # Per-layer mode (fallback for first step or non-Quest)
        k_buf = self.token_to_kv_pool.get_key_buffer(layer_id)
        v_buf = self.token_to_kv_pool.get_value_buffer(layer_id)
        self.policy.on_attention_complete(
            layer_id,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            k_buf,
            v_buf,
            forward_batch,
        )

        # Mark queries as available after first full pass through all layers
        if (
            self.policy.frequency() == Frequency.PER_LAYER
            and layer_id == self._batch_layer_ids[-1]
            and len(self._cached_queries) == len(self._batch_layer_ids)
        ):
            self._has_cached_queries = True
            self._cg_step_counter += 1
            self._cached_cg_stacked = None

        self._backup_new_token_if_swap_in(layer_id, forward_batch)

    def _backup_new_token_if_swap_in(
        self, layer_id: int, forward_batch: ForwardBatch
    ) -> None:
        """Backup new token KV to host after each layer's attention (swap-in mode)."""
        if not self.swap_in_mode or not forward_batch.forward_mode.is_decode():
            return
        end_layer = (
            self.config.end_layer
            if self.config.end_layer > 0
            else self.token_to_kv_pool.layer_num
        )
        is_last = layer_id == end_layer - 1
        bs = forward_batch.seq_lens.shape[0]
        for i in range(bs):
            req_pool_idx = int(forward_batch.req_pool_indices[i].item())
            if req_pool_idx not in self.swap_in_adapter._host_seq_lens:
                continue
            self.swap_in_adapter.backup_new_token(
                req_pool_idx,
                forward_batch.out_cache_loc[i : i + 1],
                layer_id,
                is_last,
            )

    # ---- eviction hint pipeline -------------------------------------------

    def _generate_eviction_hints(self, forward_batch: ForwardBatch) -> None:
        """Ask the policy for eviction candidates and queue hints."""
        if self.swap_in_mode:
            return
        retention = self.policy.retention_policy()
        if retention == RetentionPolicy.MASK:
            return
        candidates = self.policy.eviction_candidates(
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            forward_batch,
        )
        if candidates is None:
            return
        compact = True
        for i, cand in enumerate(candidates):
            if cand is not None and len(cand) > 0:
                self._pending_eviction_hints.append(
                    EvictionHint(
                        req_pool_idx=int(forward_batch.req_pool_indices[i].item()),
                        rid=forward_batch.rids[i],
                        evicted_positions=cand,
                        evicted_count=len(cand),
                        compact=compact,
                    )
                )

    def pop_eviction_hints(self) -> list:
        """Return and clear pending eviction hints (called by scheduler)."""
        hints = self._pending_eviction_hints
        self._pending_eviction_hints = []
        return hints

    # ---- batch pre-computation -------------------------------------------

    def _batch_precompute(
        self,
        forward_batch: ForwardBatch,
        forward_metadata: Any,
    ) -> None:
        """Batch-compute page selections and CSR indices for all layers."""
        results = self.policy.select_all_layers(
            self._cached_queries,
            self._batch_layer_ids,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            forward_batch,
        )
        self._precomputed_results = results

        # Swap-in pipeline: store results only, DMA deferred to per-layer
        if self.swap_in_mode:
            self.swap_in_adapter.prepare_pipeline(
                results, forward_batch, self._batch_layer_ids
            )
            self._precomputed_kv = {}
            self._step_precomputed = True
            return

        if hasattr(self.adapter, "apply_all_layers"):
            self._precomputed_kv = self.adapter.apply_all_layers(
                results, forward_batch, self._batch_layer_ids
            )
        elif hasattr(self.adapter, "_dense_kv_indptr"):
            self._precomputed_kv = {}
            dense_indptr = self.adapter._dense_kv_indptr
            dense_indices = self.adapter._dense_kv_indices
            for layer_id in self._batch_layer_ids:
                result = results[layer_id]
                forward_metadata.kv_indptr = dense_indptr
                forward_metadata.kv_indices = dense_indices
                self.adapter.apply(
                    result, forward_metadata, forward_batch, layer_id
                )
                self._precomputed_kv[layer_id] = (
                    forward_metadata.kv_indptr,
                    forward_metadata.kv_indices,
                )
            self.adapter.restore_dense_metadata(forward_metadata)
        else:
            self._precomputed_kv = {}
        self._step_precomputed = True

    # ---- CUDA graph support --------------------------------------------

    def _build_stacked_queries_gqa(self, actual_bs: int) -> torch.Tensor:
        """Build contiguous [L, bs, H_kv, D] query tensor with GQA averaging."""
        layer_ids = self._batch_layer_ids
        stacked = torch.stack([self._cached_queries[lid][:actual_bs] for lid in layer_ids])
        num_q_heads = stacked.shape[2]
        first_lid = layer_ids[0]
        if first_lid in self.policy._page_k_min:
            num_kv_heads = self.policy._page_k_min[first_lid].shape[-2]
        else:
            num_kv_heads = num_q_heads
        if num_q_heads != num_kv_heads:
            heads_per_group = num_q_heads // num_kv_heads
            L, bs = stacked.shape[0], stacked.shape[1]
            head_dim = stacked.shape[3]
            stacked = stacked.view(
                L, bs, num_kv_heads, heads_per_group, head_dim
            ).mean(dim=3)
        return stacked

    def prepare_cuda_graph_replay(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """Fill per-layer Quest buffers for CUDA graph replay.

        ``bs`` is the CG (padded) batch size, which may be larger than the
        actual number of requests in ``forward_batch``.  Dense indices in
        ``attn_backend.kv_indptr`` (Triton/FlashInfer) or
        ``metadata.page_table`` (fa3) have already been set by
        ``init_forward_metadata_replay_cuda_graph`` using padded seq_lens,
        so they are valid for the full ``bs`` range.
        """
        self._init_layer_ids()

        if self.swap_in_mode:
            return self._prepare_cg_swap_in(forward_batch, attn_backend, bs)

        use_page_table = hasattr(attn_backend, "quest_page_table_bufs")
        if use_page_table:
            return self._prepare_cuda_graph_replay_fa3(
                forward_batch, attn_backend, bs
            )

        use_flashinfer_wrappers = hasattr(attn_backend, "quest_kse_wrappers")
        if use_flashinfer_wrappers:
            return self._prepare_cuda_graph_replay_flashinfer(
                forward_batch, attn_backend, bs
            )

        full_indptr = attn_backend.kv_indptr
        full_indices = attn_backend.cuda_graph_kv_indices

        if not self._has_cached_queries or not self._cached_queries:
            self._fill_full_attention_bufs(attn_backend, full_indptr, full_indices, bs)
            return

        first_q = next(iter(self._cached_queries.values()))
        actual_bs = first_q.shape[0]
        actual_bs = min(actual_bs, forward_batch.batch_size, bs)

        use_fused = (
            quest_csr_fill_triton is not None
            and hasattr(attn_backend, "quest_kv_indptr_flat")
            and hasattr(self.policy, "select_all_layers_cg")
            and self.policy._page_k_min_all is not None
        )

        if use_fused:
            self._prepare_cg_fused(
                forward_batch, attn_backend, bs, actual_bs,
                full_indptr, full_indices,
            )
        else:
            self._prepare_cg_legacy(
                forward_batch, attn_backend, bs, actual_bs,
                full_indptr, full_indices,
            )

    def _prepare_cg_fused(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
        actual_bs: int,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
    ) -> None:
        """Fused CG path: contiguous storage + Triton CSR fill kernel."""
        self._init_cg_bounds(attn_backend.max_context_len)

        is_scoring_step = (
            self._cg_score_interval <= 1
            or self._cached_cg_stacked is None
            or self._cg_step_counter % self._cg_score_interval == 0
        )

        if is_scoring_step:
            stacked_q = self._build_stacked_queries_gqa(actual_bs)
            all_indices, all_valid_lengths, sparse_mask = (
                self.policy.select_all_layers_cg(
                    stacked_q,
                    self._batch_layer_ids,
                    forward_batch.req_pool_indices[:actual_bs],
                    forward_batch.seq_lens[:actual_bs],
                    forward_batch,
                    max_pages_hint=self._max_pages_cg,
                    max_budget_hint=self._max_budget_cg,
                )
            )
            self._cached_cg_stacked = (all_indices, all_valid_lengths, sparse_mask)
        else:
            all_indices, all_valid_lengths, sparse_mask = self._cached_cg_stacked

        self._cg_step_counter += 1

        if not sparse_mask.any():
            self._fill_full_attention_bufs(attn_backend, full_indptr, full_indices, bs)
            return

        # Extend sparse_mask to full bs (padded items → dense fallback)
        if actual_bs < bs:
            full_sparse_mask = torch.zeros(bs, dtype=torch.bool, device=sparse_mask.device)
            full_sparse_mask[:actual_bs] = sparse_mask
        else:
            full_sparse_mask = sparse_mask

        num_layers = len(self._batch_layer_ids)

        # Launch Triton kernel: all layers in parallel
        quest_csr_fill_triton[(num_layers,)](
            all_indices,
            all_valid_lengths,
            full_sparse_mask,
            forward_batch.req_to_token_pool.req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            attn_backend.quest_kv_indptr_flat,
            attn_backend.quest_kv_indices_flat,
            full_indptr,
            full_indices,
            req_to_token_stride=forward_batch.req_to_token_pool.req_to_token.stride(0),
            sel_stride_0=all_indices.stride(0),
            sel_stride_1=all_indices.stride(1),
            vl_stride=all_valid_lengths.stride(0),
            indptr_stride=attn_backend.quest_kv_indptr_flat.stride(0),
            indices_stride=attn_backend.quest_kv_indices_flat.stride(0),
            num_reqs=bs,
            page_size=self.config.page_size,
        )

        # get_num_kv_splits per layer (small, keep in Python)
        for lid_idx in range(num_layers):
            filled_lens = (
                attn_backend.quest_kv_indptr_bufs[lid_idx][1 : bs + 1]
                - attn_backend.quest_kv_indptr_bufs[lid_idx][:bs]
            )
            attn_backend.get_num_kv_splits(
                attn_backend.quest_num_kv_splits_bufs[lid_idx][:bs],
                filled_lens,
            )

        self._step_precomputed = True

    def _prepare_cg_swap_in(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """CG replay path for swap-in mode: DMA + fill flat buffers."""
        full_indptr = attn_backend.kv_indptr
        full_indices = attn_backend.cuda_graph_kv_indices

        if not self._has_cached_queries or not self._cached_queries:
            self._fill_full_attention_bufs(
                attn_backend, full_indptr, full_indices, bs
            )
            return

        actual_bs = min(forward_batch.batch_size, bs)
        self._init_cg_bounds(attn_backend.max_context_len)

        stacked_q = self._build_stacked_queries_gqa(actual_bs)
        all_indices, all_valid_lengths, sparse_mask = (
            self.policy.select_all_layers_cg(
                stacked_q,
                self._batch_layer_ids,
                forward_batch.req_pool_indices[:actual_bs],
                forward_batch.seq_lens[:actual_bs],
                forward_batch,
                max_pages_hint=self._max_pages_cg,
                max_budget_hint=self._max_budget_cg,
            )
        )

        self._cg_step_counter += 1

        if not sparse_mask.any():
            self._fill_full_attention_bufs(
                attn_backend, full_indptr, full_indices, bs
            )
            return

        self.swap_in_adapter.prepare_for_cuda_graph(
            all_indices,
            all_valid_lengths,
            sparse_mask,
            forward_batch,
            self._batch_layer_ids,
            attn_backend.quest_kv_indptr_bufs,
            attn_backend.quest_kv_indices_bufs,
            attn_backend.quest_num_kv_splits_bufs,
            full_indptr,
            full_indices,
            bs,
            attn_backend.get_num_kv_splits,
        )

        self._step_precomputed = True

    def _prepare_cg_legacy(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
        actual_bs: int,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
    ) -> None:
        """Legacy CG path: dict-based storage + Python loops."""
        is_scoring_step = (
            self._cg_score_interval <= 1
            or self._cached_cg_selections is None
            or self._cg_step_counter % self._cg_score_interval == 0
        )

        self.adapter.save_dense_metadata(attn_backend.forward_metadata)

        if is_scoring_step:
            results = self.policy.select_all_layers(
                self._cached_queries,
                self._batch_layer_ids,
                forward_batch.req_pool_indices[:actual_bs],
                forward_batch.seq_lens[:actual_bs],
                forward_batch,
            )

            if self._cached_cg_selections is not None:
                self._measure_page_diff(results)

            self._cached_cg_selections = results
        else:
            results = self._cached_cg_selections

        self._cg_step_counter += 1

        first_result = results[self._batch_layer_ids[0]]
        if not first_result.sparse_mask.any():
            self._fill_full_attention_bufs(attn_backend, full_indptr, full_indices, bs)
            return

        kv_results = self.adapter.apply_all_layers(
            results, forward_batch, self._batch_layer_ids
        )

        self._fill_sparse_bufs(
            attn_backend, kv_results, full_indptr, full_indices, bs, actual_bs
        )

        self._step_precomputed = True

    def _fill_full_attention_bufs(
        self,
        attn_backend: Any,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
        bs: int,
    ) -> None:
        """Fill all per-layer CG buffers with full-attention indices (dense fallback)."""
        total = int(full_indptr[bs].item())
        # Compute num_kv_splits from the dense indptr (valid for full bs)
        dense_lens = full_indptr[1 : bs + 1] - full_indptr[:bs]
        for lid_idx in range(len(self._batch_layer_ids)):
            buf_indptr = attn_backend.quest_kv_indptr_bufs[lid_idx]
            buf_indices = attn_backend.quest_kv_indices_bufs[lid_idx]
            buf_indptr[: bs + 1] = full_indptr[: bs + 1]
            safe = min(total, buf_indices.shape[0])
            buf_indices[:safe] = full_indices[:safe]
            attn_backend.get_num_kv_splits(
                attn_backend.quest_num_kv_splits_bufs[lid_idx][:bs],
                dense_lens,
            )
        self._step_precomputed = True

    def _fill_sparse_bufs(
        self,
        attn_backend: Any,
        kv_results: dict,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
        bs: int,
        actual_bs: int,
    ) -> None:
        """Fill per-layer CG buffers from sparse kv_results."""
        for lid_idx, lid in enumerate(self._batch_layer_ids):
            buf_indptr = attn_backend.quest_kv_indptr_bufs[lid_idx]
            buf_indices = attn_backend.quest_kv_indices_bufs[lid_idx]

            if lid in kv_results:
                indptr, indices = kv_results[lid]
                n = min(actual_bs + 1, indptr.shape[0])
                buf_indptr[:n] = indptr[:n]
                total_sparse = int(buf_indptr[actual_bs].item()) if actual_bs < n else 0
                safe = min(total_sparse, buf_indices.shape[0])
                if safe > 0:
                    buf_indices[:safe] = indices[:safe]

            if actual_bs < bs:
                buf_indptr[actual_bs + 1 : bs + 1] = full_indptr[actual_bs + 1 : bs + 1]
                pad_start = int(buf_indptr[actual_bs].item())
                pad_end = int(full_indptr[bs].item())
                pad_len = pad_end - pad_start
                if pad_len > 0:
                    safe_pad = min(pad_len, buf_indices.shape[0] - pad_start)
                    if safe_pad > 0:
                        full_pad_start = int(full_indptr[actual_bs].item())
                        buf_indices[pad_start : pad_start + safe_pad] = (
                            full_indices[full_pad_start : full_pad_start + safe_pad]
                        )

            filled_lens = buf_indptr[1 : bs + 1] - buf_indptr[:bs]
            attn_backend.get_num_kv_splits(
                attn_backend.quest_num_kv_splits_bufs[lid_idx][:bs],
                filled_lens,
            )

    def _prepare_cuda_graph_replay_fa3(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """fa3 CG replay: fill per-layer page_table + cache_seqlens buffers."""
        metadata = attn_backend.forward_metadata
        full_page_table = metadata.page_table
        full_cache_seqlens = metadata.cache_seqlens_int32

        if not self._has_cached_queries or not self._cached_queries:
            self._fill_full_attention_bufs_fa3(
                attn_backend, full_page_table, full_cache_seqlens, bs
            )
            return

        first_q = next(iter(self._cached_queries.values()))
        actual_bs = first_q.shape[0]
        actual_bs = min(actual_bs, forward_batch.batch_size, bs)

        self.adapter.save_dense_metadata(metadata)

        results = self.policy.select_all_layers(
            self._cached_queries,
            self._batch_layer_ids,
            forward_batch.req_pool_indices[:actual_bs],
            forward_batch.seq_lens[:actual_bs],
            forward_batch,
        )

        first_result = results[self._batch_layer_ids[0]]
        if not first_result.sparse_mask.any():
            self._fill_full_attention_bufs_fa3(
                attn_backend, full_page_table, full_cache_seqlens, bs
            )
            return

        self._fill_sparse_bufs_fa3(
            attn_backend, results, forward_batch,
            full_page_table, full_cache_seqlens, bs, actual_bs,
        )

        self._step_precomputed = True

    def _fill_full_attention_bufs_fa3(
        self,
        attn_backend: Any,
        full_page_table: "torch.Tensor",
        full_cache_seqlens: "torch.Tensor",
        bs: int,
    ) -> None:
        """Fill fa3 per-layer CG buffers with full-attention data."""
        for lid_idx in range(len(self._batch_layer_ids)):
            buf_pt = attn_backend.quest_page_table_bufs[lid_idx]
            buf_sl = attn_backend.quest_cache_seqlens_bufs[lid_idx]
            cols = min(full_page_table.shape[1], buf_pt.shape[1])
            buf_pt[:bs, :cols] = full_page_table[:bs, :cols]
            buf_sl[:bs] = full_cache_seqlens[:bs]
        self._step_precomputed = True

    def _fill_sparse_bufs_fa3(
        self,
        attn_backend: Any,
        results: dict,
        forward_batch: "ForwardBatch",
        full_page_table: "torch.Tensor",
        full_cache_seqlens: "torch.Tensor",
        bs: int,
        actual_bs: int,
    ) -> None:
        """Fill fa3 per-layer CG buffers from sparse SelectionResults."""
        import torch

        page_size = self.config.page_size
        backend_page_size = attn_backend.page_size
        pages_per_sparse = page_size // backend_page_size

        # Try fused Triton kernel path
        if (
            quest_fa3_fill_triton is not None
            and hasattr(attn_backend, "quest_page_table_flat")
        ):
            self._fill_sparse_bufs_fa3_kernel(
                attn_backend, results, forward_batch,
                full_page_table, full_cache_seqlens, bs, actual_bs,
                pages_per_sparse,
            )
            return

        # Fallback: Python loop
        self._fill_sparse_bufs_fa3_fallback(
            attn_backend, results, forward_batch,
            full_page_table, full_cache_seqlens, bs, actual_bs,
            pages_per_sparse,
        )

    def _fill_sparse_bufs_fa3_kernel(
        self,
        attn_backend: Any,
        results: dict,
        forward_batch: "ForwardBatch",
        full_page_table: "torch.Tensor",
        full_cache_seqlens: "torch.Tensor",
        bs: int,
        actual_bs: int,
        pages_per_sparse: int,
    ) -> None:
        """Fused Triton kernel path for fa3 per-layer page_table fill."""
        num_layers = len(self._batch_layer_ids)
        first_result = results[self._batch_layer_ids[0]]
        sparse_mask = first_result.sparse_mask[:actual_bs]

        # Stack per-layer selections into [num_layers, actual_bs, max_sel]
        max_sel = max(
            results[lid].selected_indices.shape[1]
            for lid in self._batch_layer_ids
            if lid in results
        )
        all_indices = torch.zeros(
            num_layers, actual_bs, max_sel,
            dtype=torch.int32, device=sparse_mask.device,
        )
        all_valid_lengths = torch.zeros(
            num_layers, actual_bs,
            dtype=torch.int32, device=sparse_mask.device,
        )
        for lid_idx, lid in enumerate(self._batch_layer_ids):
            if lid in results:
                r = results[lid]
                ms = r.selected_indices.shape[1]
                all_indices[lid_idx, :actual_bs, :ms] = r.selected_indices[:actual_bs]
                all_valid_lengths[lid_idx, :actual_bs] = r.valid_lengths[:actual_bs]

        if actual_bs < bs:
            full_sparse_mask = torch.zeros(
                bs, dtype=torch.bool, device=sparse_mask.device
            )
            full_sparse_mask[:actual_bs] = sparse_mask
        else:
            full_sparse_mask = sparse_mask

        page_block = triton.next_power_of_2(max(pages_per_sparse, 1))
        if page_block < 16:
            page_block = 16

        quest_fa3_fill_triton[(num_layers,)](
            all_indices,
            all_valid_lengths,
            full_sparse_mask,
            full_page_table,
            full_cache_seqlens,
            attn_backend.quest_page_table_flat,
            attn_backend.quest_cache_seqlens_flat,
            sel_stride_layer=all_indices.stride(0),
            sel_stride_row=all_indices.stride(1),
            vl_stride=all_valid_lengths.stride(0),
            full_pt_stride_row=full_page_table.stride(0),
            out_pt_stride_layer=attn_backend.quest_page_table_flat.stride(0),
            out_pt_stride_row=attn_backend.quest_page_table_flat.stride(1),
            out_sl_stride=attn_backend.quest_cache_seqlens_flat.stride(0),
            num_reqs=bs,
            pages_per_sparse=pages_per_sparse,
            max_sparse_cols=attn_backend.quest_max_sparse_backend_pages,
            PAGE_BLOCK=page_block,
            COPY_BLOCK=512,
        )

    def _fill_sparse_bufs_fa3_fallback(
        self,
        attn_backend: Any,
        results: dict,
        forward_batch: "ForwardBatch",
        full_page_table: "torch.Tensor",
        full_cache_seqlens: "torch.Tensor",
        bs: int,
        actual_bs: int,
        pages_per_sparse: int,
    ) -> None:
        """Python fallback for fa3 per-layer page_table fill."""
        import torch

        max_backend_cols = full_page_table.shape[1]
        backend_page_size = attn_backend.page_size
        offsets = torch.arange(
            pages_per_sparse, device=full_page_table.device
        )

        for lid_idx, lid in enumerate(self._batch_layer_ids):
            buf_pt = attn_backend.quest_page_table_bufs[lid_idx]
            buf_sl = attn_backend.quest_cache_seqlens_bufs[lid_idx]

            if lid not in results:
                continue

            result = results[lid]
            sel = result.selected_indices[:actual_bs]
            vlen = result.valid_lengths[:actual_bs]
            sparse_mask = result.sparse_mask[:actual_bs]

            dense_mask = ~sparse_mask
            if dense_mask.any():
                cols = min(max_backend_cols, buf_pt.shape[1])
                dense_idx = dense_mask.nonzero(as_tuple=True)[0]
                buf_pt[dense_idx, :cols] = full_page_table[dense_idx, :cols]
                buf_sl[dense_idx] = full_cache_seqlens[dense_idx]

            sparse_idx = sparse_mask.nonzero(as_tuple=True)[0]
            for i_t in sparse_idx:
                i = i_t.item()
                n_sel = int(vlen[i].item())
                if n_sel == 0:
                    buf_sl[i] = 0
                    continue
                selected = sel[i, :n_sel].long()
                bp_indices = (
                    selected.unsqueeze(1) * pages_per_sparse + offsets
                ).reshape(-1)
                bp_indices = bp_indices[bp_indices < max_backend_cols]
                n_bp = min(bp_indices.shape[0], buf_pt.shape[1])
                if n_bp > 0:
                    buf_pt[i, :n_bp] = full_page_table[i, bp_indices[:n_bp]]
                buf_sl[i] = n_bp * backend_page_size

            if actual_bs < bs:
                cols = min(full_page_table.shape[1], buf_pt.shape[1])
                buf_pt[actual_bs:bs, :cols] = full_page_table[
                    actual_bs:bs, :cols
                ]
                buf_sl[actual_bs:bs] = full_cache_seqlens[actual_bs:bs]

    # ------------------------------------------------------------------
    # FlashInfer CG replay
    # ------------------------------------------------------------------

    def _prepare_cuda_graph_replay_flashinfer(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """FlashInfer CG replay: fill per-layer CSR buffers + fast_decode_plan."""
        full_indptr = attn_backend.kv_indptr[0]
        full_indices = attn_backend.cuda_graph_kv_indices[0]

        if not self._has_cached_queries or not self._cached_queries:
            self._fill_full_attention_bufs_flashinfer(
                attn_backend, full_indptr, full_indices, bs
            )
            return

        first_q = next(iter(self._cached_queries.values()))
        actual_bs = first_q.shape[0]
        actual_bs = min(actual_bs, forward_batch.batch_size, bs)

        results = self.policy.select_all_layers(
            self._cached_queries,
            self._batch_layer_ids,
            forward_batch.req_pool_indices[:actual_bs],
            forward_batch.seq_lens[:actual_bs],
            forward_batch,
        )

        first_result = results[self._batch_layer_ids[0]]
        if not first_result.sparse_mask.any():
            self._fill_full_attention_bufs_flashinfer(
                attn_backend, full_indptr, full_indices, bs
            )
            return

        self._fill_sparse_bufs_flashinfer(
            attn_backend, results, forward_batch,
            full_indptr, full_indices, bs, actual_bs,
        )

        self._step_precomputed = True

    def _fill_full_attention_bufs_flashinfer(
        self,
        attn_backend: Any,
        full_indptr: "torch.Tensor",
        full_indices: "torch.Tensor",
        bs: int,
    ) -> None:
        """Fill FlashInfer per-layer CG buffers with full-attention CSR data."""
        total = int(full_indptr[bs].item())
        for lid_idx in range(len(self._batch_layer_ids)):
            buf_indptr = attn_backend.quest_kv_indptr_bufs[lid_idx]
            buf_indices = attn_backend.quest_kv_indices_bufs[lid_idx]
            buf_indptr[: bs + 1] = full_indptr[: bs + 1]
            safe = min(total, buf_indices.shape[0])
            buf_indices[:safe] = full_indices[:safe]
        self._replan_flashinfer_wrappers(attn_backend, bs)
        self._step_precomputed = True

    def _fill_sparse_bufs_flashinfer(
        self,
        attn_backend: Any,
        results: dict,
        forward_batch: "ForwardBatch",
        full_indptr: "torch.Tensor",
        full_indices: "torch.Tensor",
        bs: int,
        actual_bs: int,
    ) -> None:
        """Fill FlashInfer per-layer CG buffers from sparse SelectionResults."""
        import torch

        page_size = self.config.page_size
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        req_pool_indices = forward_batch.req_pool_indices[:actual_bs]
        seq_lens = forward_batch.seq_lens[:actual_bs]
        max_req_slots = req_to_token.shape[1]
        device = full_indptr.device

        page_offsets = torch.arange(page_size, device=device)

        for lid_idx, lid in enumerate(self._batch_layer_ids):
            buf_indptr = attn_backend.quest_kv_indptr_bufs[lid_idx]
            buf_indices = attn_backend.quest_kv_indices_bufs[lid_idx]

            if lid not in results:
                buf_indptr[: bs + 1] = full_indptr[: bs + 1]
                safe = min(int(full_indptr[bs].item()), buf_indices.shape[0])
                buf_indices[:safe] = full_indices[:safe]
                continue

            result = results[lid]
            sel = result.selected_indices[:actual_bs]
            vlen = result.valid_lengths[:actual_bs]
            sparse_mask = result.sparse_mask[:actual_bs]

            max_sel = sel.shape[1]
            total_slots = max_sel * page_size

            page_starts = sel.long() * page_size
            token_positions = (
                page_starts.unsqueeze(2)
                + page_offsets.unsqueeze(0).unsqueeze(0)
            ).reshape(actual_bs, total_slots)

            page_valid = (
                torch.arange(max_sel, device=device).unsqueeze(0)
                < vlen.unsqueeze(1)
            )
            page_valid_expanded = (
                page_valid.unsqueeze(2)
                .expand(-1, -1, page_size)
                .reshape(actual_bs, total_slots)
            )
            token_valid = token_positions < seq_lens.unsqueeze(1)
            valid_mask = page_valid_expanded & token_valid

            sparse_counts = valid_mask.sum(dim=1)
            dense_counts = full_indptr[1 : actual_bs + 1] - full_indptr[:actual_bs]
            token_counts = torch.where(sparse_mask, sparse_counts, dense_counts)

            buf_indptr[0] = 0
            buf_indptr[1 : actual_bs + 1] = torch.cumsum(token_counts, dim=0)

            safe_positions = token_positions.clamp(min=0, max=max_req_slots - 1)
            req_idx_expanded = req_pool_indices.unsqueeze(1).expand(
                -1, total_slots
            )
            all_phys = req_to_token[req_idx_expanded, safe_positions]

            for i in range(actual_bs):
                out_start = int(buf_indptr[i].item())
                count = int(token_counts[i].item())
                if count == 0:
                    continue
                if not sparse_mask[i]:
                    d_start = int(full_indptr[i].item())
                    buf_indices[out_start : out_start + count] = (
                        full_indices[d_start : d_start + count]
                    )
                else:
                    phys = all_phys[i][valid_mask[i]]
                    buf_indices[out_start : out_start + count] = phys.to(
                        buf_indices.dtype
                    )[:count]

            if actual_bs < bs:
                buf_indptr[actual_bs + 1 : bs + 1] = full_indptr[
                    actual_bs + 1 : bs + 1
                ]
                pad_start = int(buf_indptr[actual_bs].item())
                pad_end = int(full_indptr[bs].item())
                pad_len = pad_end - pad_start
                if pad_len > 0:
                    safe_pad = min(pad_len, buf_indices.shape[0] - pad_start)
                    if safe_pad > 0:
                        full_pad_start = int(full_indptr[actual_bs].item())
                        buf_indices[
                            pad_start : pad_start + safe_pad
                        ] = full_indices[
                            full_pad_start : full_pad_start + safe_pad
                        ]

        self._replan_flashinfer_wrappers(attn_backend, bs)

    def _replan_flashinfer_wrappers(
        self,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """Call fast_decode_plan on each per-layer wrapper after buffer fill."""
        wrappers_dict = getattr(attn_backend, "quest_kse_wrappers", None)
        if wrappers_dict is None:
            return
        wrappers = wrappers_dict.get(bs)
        if wrappers is None:
            return
        params = attn_backend.quest_plan_params
        for lid_idx in range(len(self._batch_layer_ids)):
            w = wrappers[lid_idx]
            w.begin_forward(
                attn_backend.quest_kv_indptr_bufs[lid_idx][: bs + 1],
                attn_backend.quest_kv_indices_bufs[lid_idx],
                attn_backend.kv_last_page_len[:bs],
                params["num_qo_heads"],
                params["num_kv_heads"],
                params["head_dim"],
                params["page_size"],
                data_type=params["data_type"],
                q_data_type=params["q_data_type"],
            )

    def _measure_page_diff(self, fresh_results: dict) -> None:
        """Compare fresh page selection to cached selection for diff tracking."""
        cached = self._cached_cg_selections
        if cached is None:
            return
        total_diff = 0
        total_pages = 0
        for lid in self._batch_layer_ids:
            if lid not in fresh_results or lid not in cached:
                continue
            fresh_sel = fresh_results[lid].selected_indices
            cached_sel = cached[lid].selected_indices
            fresh_vlen = fresh_results[lid].valid_lengths
            cached_vlen = cached[lid].valid_lengths
            bs = min(fresh_sel.shape[0], cached_sel.shape[0])
            for i in range(bs):
                fv = int(fresh_vlen[i].item())
                cv = int(cached_vlen[i].item())
                if fv == 0 and cv == 0:
                    continue
                fresh_set = set(fresh_sel[i, :fv].tolist())
                cached_set = set(cached_sel[i, :cv].tolist())
                diff = len(fresh_set.symmetric_difference(cached_set))
                total_diff += diff
                total_pages += max(len(fresh_set), len(cached_set))
        if total_pages > 0:
            ratio = total_diff / total_pages
            self._cg_page_diff_sum += ratio
            self._cg_page_diff_count += 1
            if self._cg_page_diff_count % 50 == 0:
                avg = self._cg_page_diff_sum / self._cg_page_diff_count
                logger.info(
                    "KSE score-cache page diff: avg=%.4f over %d scoring steps",
                    avg,
                    self._cg_page_diff_count,
                )

    def prepare_uniform_cuda_graph_replay(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """CG replay for uniform policies (ChunkKV, StreamingLLM) on all backends."""
        self._init_layer_ids()
        use_page_table = hasattr(attn_backend, "quest_page_table_bufs")
        if use_page_table:
            return self._prepare_uniform_cg_fa3(forward_batch, attn_backend, bs)
        use_flashinfer = hasattr(attn_backend, "quest_kse_wrappers")
        if use_flashinfer:
            return self._prepare_uniform_cg_flashinfer(
                forward_batch, attn_backend, bs
            )
        if self.config.policy_name == "chunkkv":
            return self._prepare_chunkkv_cg_triton(
                forward_batch, attn_backend, bs
            )

    def _prepare_chunkkv_cg_triton(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """Fill shared KSE CG buffers for ChunkKV on Triton (same indices all layers)."""
        actual_bs = min(bs, forward_batch.batch_size)
        page_size = self.config.page_size

        result = self.policy.select(
            query=None,
            layer_id=-1,
            req_pool_indices=forward_batch.req_pool_indices[:actual_bs],
            seq_lens=forward_batch.seq_lens[:actual_bs],
            forward_batch=forward_batch,
        )

        req_to_token = self.req_to_token_pool.req_to_token
        kse_indptr = attn_backend.kse_kv_indptr
        kse_indices = attn_backend.cuda_graph_kse_kv_indices
        kse_splits = attn_backend.cuda_graph_kse_num_kv_splits
        offsets_range = torch.arange(page_size, device=self.policy.device)

        kse_indptr[0] = 0
        offset = 0

        for i in range(actual_bs):
            req_idx = forward_batch.req_pool_indices[i]
            sl = int(forward_batch.seq_lens[i].item())

            if not result.sparse_mask[i]:
                count = sl
                kse_indices[offset : offset + count] = req_to_token[
                    req_idx, :count
                ].to(torch.int64)
            else:
                n_pages = int(result.valid_lengths[i].item())
                pages = result.selected_indices[i, :n_pages].long()
                positions = (
                    pages.unsqueeze(1) * page_size + offsets_range
                ).reshape(-1)
                valid = positions < sl
                valid_pos = positions[valid]
                count = valid_pos.shape[0]
                kse_indices[offset : offset + count] = req_to_token[
                    req_idx, valid_pos
                ].to(torch.int64)

            kse_indptr[i + 1] = offset + count
            offset += count

        dense_indptr = attn_backend.kv_indptr
        dense_indices = attn_backend.cuda_graph_kv_indices
        for i in range(actual_bs, bs):
            d_start = int(dense_indptr[i].item())
            d_end = int(dense_indptr[i + 1].item())
            count = d_end - d_start
            safe = min(count, kse_indices.shape[0] - offset)
            if safe > 0:
                kse_indices[offset : offset + safe] = dense_indices[
                    d_start : d_start + safe
                ]
            kse_indptr[i + 1] = offset + max(safe, 0)
            offset += max(safe, 0)

        sparse_lens = kse_indptr[1 : bs + 1] - kse_indptr[:bs]
        attn_backend.get_num_kv_splits(kse_splits[:bs], sparse_lens)

    def _prepare_uniform_cg_flashinfer(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """FlashInfer CG for uniform policies (ChunkKV, StreamingLLM)."""
        full_indptr = attn_backend.kv_indptr[0]
        full_indices = attn_backend.cuda_graph_kv_indices[0]
        actual_bs = min(bs, forward_batch.batch_size)

        result = self.policy.select(
            query=None,
            layer_id=-1,
            req_pool_indices=forward_batch.req_pool_indices[:actual_bs],
            seq_lens=forward_batch.seq_lens[:actual_bs],
            forward_batch=forward_batch,
        )

        if not result.sparse_mask.any():
            self._fill_full_attention_bufs_flashinfer(
                attn_backend, full_indptr, full_indices, bs
            )
            return

        use_kernel = (
            quest_csr_fill_triton is not None
            and hasattr(attn_backend, "quest_kv_indptr_flat")
            and self.policy.granularity() == Granularity.PAGE
        )

        if use_kernel:
            self._prepare_uniform_cg_flashinfer_kernel(
                forward_batch, attn_backend, bs, actual_bs,
                result, full_indptr, full_indices,
            )
        else:
            self._prepare_uniform_cg_flashinfer_fallback(
                forward_batch, attn_backend, bs, actual_bs,
                result, full_indptr, full_indices,
            )

        self._replan_flashinfer_wrappers(attn_backend, bs)
        self._step_precomputed = True

    def _prepare_uniform_cg_flashinfer_kernel(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
        actual_bs: int,
        result,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
    ) -> None:
        """Kernel path: reuse quest_csr_fill_triton for FlashInfer CSR fill."""
        num_layers = len(self._batch_layer_ids)
        sel = result.selected_indices[:actual_bs]
        vlen = result.valid_lengths[:actual_bs]
        sparse_mask = result.sparse_mask[:actual_bs]

        all_indices = sel.unsqueeze(0).expand(num_layers, -1, -1).contiguous()
        all_valid_lengths = vlen.unsqueeze(0).expand(num_layers, -1).contiguous()

        if actual_bs < bs:
            full_sparse_mask = torch.zeros(
                bs, dtype=torch.bool, device=sparse_mask.device
            )
            full_sparse_mask[:actual_bs] = sparse_mask
        else:
            full_sparse_mask = sparse_mask

        quest_csr_fill_triton[(num_layers,)](
            all_indices,
            all_valid_lengths,
            full_sparse_mask,
            forward_batch.req_to_token_pool.req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            attn_backend.quest_kv_indptr_flat,
            attn_backend.quest_kv_indices_flat,
            full_indptr,
            full_indices,
            req_to_token_stride=forward_batch.req_to_token_pool.req_to_token.stride(0),
            sel_stride_0=all_indices.stride(0),
            sel_stride_1=all_indices.stride(1),
            vl_stride=all_valid_lengths.stride(0),
            indptr_stride=attn_backend.quest_kv_indptr_flat.stride(0),
            indices_stride=attn_backend.quest_kv_indices_flat.stride(0),
            num_reqs=bs,
            page_size=self.config.page_size,
        )

    def _prepare_uniform_cg_flashinfer_fallback(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
        actual_bs: int,
        result,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
    ) -> None:
        """Python fallback for FlashInfer CSR fill."""
        buf_indptr = attn_backend.quest_kv_indptr_bufs[0]
        buf_indices = attn_backend.quest_kv_indices_bufs[0]

        page_size = self.config.page_size
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        req_pool_indices = forward_batch.req_pool_indices[:actual_bs]
        seq_lens = forward_batch.seq_lens[:actual_bs]
        device = full_indptr.device
        is_page = self.policy.granularity() == Granularity.PAGE

        if is_page:
            sel = result.selected_indices[:actual_bs]
            vlen = result.valid_lengths[:actual_bs]
            sparse_mask = result.sparse_mask[:actual_bs]
            max_sel = sel.shape[1]
            page_offsets = torch.arange(page_size, device=device)
            total_slots = max_sel * page_size
            page_starts = sel.long() * page_size
            token_positions = (
                page_starts.unsqueeze(2)
                + page_offsets.unsqueeze(0).unsqueeze(0)
            ).reshape(actual_bs, total_slots)
            page_valid = (
                torch.arange(max_sel, device=device).unsqueeze(0)
                < vlen.unsqueeze(1)
            )
            page_valid_expanded = (
                page_valid.unsqueeze(2)
                .expand(-1, -1, page_size)
                .reshape(actual_bs, total_slots)
            )
            token_valid = token_positions < seq_lens.unsqueeze(1)
            valid_mask = page_valid_expanded & token_valid
            sparse_counts = valid_mask.sum(dim=1)
        else:
            sel = result.selected_indices[:actual_bs]
            vlen = result.valid_lengths[:actual_bs]
            sparse_mask = result.sparse_mask[:actual_bs]
            max_sel = sel.shape[1]
            token_positions = sel.long()
            valid_mask = (
                torch.arange(max_sel, device=device).unsqueeze(0)
                < vlen.unsqueeze(1)
            )
            total_slots = max_sel
            sparse_counts = vlen

        dense_counts = full_indptr[1 : actual_bs + 1] - full_indptr[:actual_bs]
        token_counts = torch.where(sparse_mask, sparse_counts, dense_counts)

        buf_indptr[0] = 0
        buf_indptr[1 : actual_bs + 1] = torch.cumsum(token_counts, dim=0)

        max_req_slots = req_to_token.shape[1]
        safe_positions = token_positions.clamp(min=0, max=max_req_slots - 1)
        req_idx_expanded = req_pool_indices.unsqueeze(1).expand(
            -1, total_slots
        )
        all_phys = req_to_token[req_idx_expanded, safe_positions]

        for i in range(actual_bs):
            out_start = int(buf_indptr[i].item())
            count = int(token_counts[i].item())
            if count == 0:
                continue
            if not sparse_mask[i]:
                d_start = int(full_indptr[i].item())
                buf_indices[out_start : out_start + count] = (
                    full_indices[d_start : d_start + count]
                )
            else:
                phys = all_phys[i][valid_mask[i]]
                buf_indices[out_start : out_start + count] = phys.to(
                    buf_indices.dtype
                )[:count]

        if actual_bs < bs:
            buf_indptr[actual_bs + 1 : bs + 1] = full_indptr[
                actual_bs + 1 : bs + 1
            ]
            pad_start = int(buf_indptr[actual_bs].item())
            pad_end = int(full_indptr[bs].item())
            pad_len = pad_end - pad_start
            if pad_len > 0:
                safe_pad = min(pad_len, buf_indices.shape[0] - pad_start)
                if safe_pad > 0:
                    full_pad_start = int(full_indptr[actual_bs].item())
                    buf_indices[
                        pad_start : pad_start + safe_pad
                    ] = full_indices[
                        full_pad_start : full_pad_start + safe_pad
                    ]

        total = int(buf_indptr[bs].item())
        for lid_idx in range(1, len(self._batch_layer_ids)):
            other_indptr = attn_backend.quest_kv_indptr_bufs[lid_idx]
            other_indices = attn_backend.quest_kv_indices_bufs[lid_idx]
            other_indptr[: bs + 1] = buf_indptr[: bs + 1]
            safe = min(total, other_indices.shape[0])
            other_indices[:safe] = buf_indices[:safe]

    def _prepare_uniform_cg_fa3(
        self,
        forward_batch: ForwardBatch,
        attn_backend: Any,
        bs: int,
    ) -> None:
        """fa3 CG for uniform PAGE-granularity policies (ChunkKV)."""
        metadata = attn_backend.forward_metadata
        full_page_table = metadata.page_table
        full_cache_seqlens = metadata.cache_seqlens_int32
        actual_bs = min(bs, forward_batch.batch_size)

        result = self.policy.select(
            query=None,
            layer_id=-1,
            req_pool_indices=forward_batch.req_pool_indices[:actual_bs],
            seq_lens=forward_batch.seq_lens[:actual_bs],
            forward_batch=forward_batch,
        )

        if not result.sparse_mask.any():
            self._fill_full_attention_bufs_fa3(
                attn_backend, full_page_table, full_cache_seqlens, bs
            )
            return

        page_size = self.config.page_size
        backend_page_size = attn_backend.page_size
        pages_per_sparse = page_size // backend_page_size

        sel = result.selected_indices[:actual_bs]
        vlen = result.valid_lengths[:actual_bs]
        sparse_mask = result.sparse_mask[:actual_bs]

        if (
            chunkkv_fa3_fill_triton is not None
            and hasattr(attn_backend, "quest_page_table_flat")
        ):
            if actual_bs < bs:
                full_sparse_mask = torch.zeros(
                    bs, dtype=torch.bool, device=sparse_mask.device
                )
                full_sparse_mask[:actual_bs] = sparse_mask
            else:
                full_sparse_mask = sparse_mask

            num_layers = len(self._batch_layer_ids)
            page_block = triton.next_power_of_2(max(pages_per_sparse, 1))
            if page_block < 16:
                page_block = 16

            chunkkv_fa3_fill_triton[(num_layers,)](
                sel,
                vlen,
                full_sparse_mask,
                full_page_table,
                full_cache_seqlens,
                attn_backend.quest_page_table_flat,
                attn_backend.quest_cache_seqlens_flat,
                sel_stride_row=sel.stride(0),
                full_pt_stride_row=full_page_table.stride(0),
                out_pt_stride_layer=attn_backend.quest_page_table_flat.stride(0),
                out_pt_stride_row=attn_backend.quest_page_table_flat.stride(1),
                out_sl_stride=attn_backend.quest_cache_seqlens_flat.stride(0),
                num_reqs=bs,
                pages_per_sparse=pages_per_sparse,
                max_sparse_cols=attn_backend.quest_max_sparse_backend_pages,
                PAGE_BLOCK=page_block,
                COPY_BLOCK=512,
            )
            self._step_precomputed = True
            return

        # Fallback: Python loop with seq_len clipping fix
        buf_pt = attn_backend.quest_page_table_bufs[0]
        buf_sl = attn_backend.quest_cache_seqlens_bufs[0]
        offsets = torch.arange(
            pages_per_sparse, device=full_page_table.device
        )

        dense_mask = ~sparse_mask
        if dense_mask.any():
            cols = min(full_page_table.shape[1], buf_pt.shape[1])
            dense_idx = dense_mask.nonzero(as_tuple=True)[0]
            buf_pt[dense_idx, :cols] = full_page_table[dense_idx, :cols]
            buf_sl[dense_idx] = full_cache_seqlens[dense_idx]

        sparse_idx = sparse_mask.nonzero(as_tuple=True)[0]
        for i_t in sparse_idx:
            i = i_t.item()
            n_sel = int(vlen[i].item())
            if n_sel == 0:
                buf_sl[i] = 0
                continue
            selected = sel[i, :n_sel].long()
            bp_indices = (
                selected.unsqueeze(1) * pages_per_sparse + offsets
            ).reshape(-1)
            seq_len_i = int(forward_batch.seq_lens[i].item())
            bp_indices = bp_indices[bp_indices < seq_len_i]
            n_bp = min(bp_indices.shape[0], buf_pt.shape[1])
            if n_bp > 0:
                buf_pt[i, :n_bp] = full_page_table[i, bp_indices[:n_bp]]
            buf_sl[i] = n_bp * backend_page_size

        if actual_bs < bs:
            cols = min(full_page_table.shape[1], buf_pt.shape[1])
            buf_pt[actual_bs:bs, :cols] = full_page_table[
                actual_bs:bs, :cols
            ]
            buf_sl[actual_bs:bs] = full_cache_seqlens[actual_bs:bs]

        for lid_idx in range(1, len(self._batch_layer_ids)):
            other_pt = attn_backend.quest_page_table_bufs[lid_idx]
            other_sl = attn_backend.quest_cache_seqlens_bufs[lid_idx]
            cols = min(buf_pt.shape[1], other_pt.shape[1])
            other_pt[:bs, :cols] = buf_pt[:bs, :cols]
            other_sl[:bs] = buf_sl[:bs]

        self._step_precomputed = True

    def after_cuda_graph_forward(self, forward_batch: ForwardBatch) -> None:
        """Update bounding boxes after CUDA graph forward pass."""
        if hasattr(self.policy, "on_all_layers_complete"):
            self.policy.on_all_layers_complete(
                self._batch_layer_ids,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch,
                self.token_to_kv_pool,
            )
        self._has_cached_queries = True

    # ---- internal -------------------------------------------------------

    def _get_selection(
        self,
        query: Optional[torch.Tensor],
        layer_id: int,
        forward_batch: ForwardBatch,
    ) -> SelectionResult:
        freq = self.policy.frequency()
        if freq == Frequency.PER_REQUEST:
            assert self._cached_result is not None
            return self._cached_result
        if freq == Frequency.PER_STEP:
            if self._cached_result is None:
                self._cached_result = self.policy.select(
                    query=query,
                    layer_id=layer_id,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    forward_batch=forward_batch,
                )
            return self._cached_result
        # PER_LAYER — always recompute
        return self.policy.select(
            query=query,
            layer_id=layer_id,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            forward_batch=forward_batch,
        )

    def _should_apply(self, layer_id: int, forward_batch: ForwardBatch) -> bool:
        if not forward_batch.forward_mode.is_decode():
            return False
        end_layer = (
            self.config.end_layer
            if self.config.end_layer > 0
            else self.token_to_kv_pool.layer_num
        )
        if layer_id < self.config.start_layer or layer_id >= end_layer:
            return False
        return True

    # ---- validation -----------------------------------------------------

    def _validate_partial_layer_eviction(
        self,
        policy: SparsityPolicy,
        config: KSEConfig,
        token_to_kv_pool: Any,
    ) -> None:
        retention = policy.retention_policy()
        if retention == RetentionPolicy.MASK:
            return
        end_layer = config.end_layer if config.end_layer > 0 else token_to_kv_pool.layer_num
        if config.start_layer != 0 or end_layer != token_to_kv_pool.layer_num:
            raise ValueError(
                "Physical eviction (EVICT) requires "
                "KSE on all layers (start_layer=0, end_layer=-1). "
                "Partial-layer KSE only supports MASK retention. "
                "Reason: token_to_kv_pool allocates per-token slots shared "
                "across all layers; freeing a slot releases KV for non-KSE "
                "layers too, causing silent corruption."
            )

    def _validate_granularity_compatibility(
        self,
        policy: SparsityPolicy,
        backend_name: str,
        config: KSEConfig,
    ) -> None:
        backend_gran = _get_backend_granularity(backend_name)
        policy_gran = policy.granularity()

        if (
            policy_gran == Granularity.TOKEN
            and backend_gran == Granularity.PAGE
        ):
            raise ValueError(
                f"Token-granularity sparse policy '{config.policy_name}' is "
                f"incompatible with page-granularity backend '{backend_name}'. "
                f"Use a token-granularity backend (FlashInfer, Triton) instead."
            )

        if (
            policy_gran == Granularity.PAGE
            and backend_gran == Granularity.PAGE
        ):
            backend_ps = config.backend_page_size
            if config.page_size < backend_ps:
                raise ValueError(
                    f"Sparse page_size ({config.page_size}) < backend "
                    f"page_size ({backend_ps}). Must be >= and an integer multiple."
                )
            if config.page_size % backend_ps != 0:
                raise ValueError(
                    f"Sparse page_size ({config.page_size}) is not an integer "
                    f"multiple of backend page_size ({backend_ps})."
                )
