"""Quest — Query-Aware, Page-granularity, Per-Layer sparsity policy.

Quest maintains per-page bounding boxes (min/max) of keys and uses the
current query to compute an upper-bound attention score for each page.
Only the top-scoring pages (plus a fixed number of recent pages) are
selected for attention.

Reference: Tang et al., "Quest: Query-Aware Sparsity for Efficient
Long-Context LLM Inference", ICML 2024.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.layers.kse.base_policy import SparsityPolicy
from sglang.srt.layers.kse.registry import register_policy
from sglang.srt.layers.kse.types import Frequency, Granularity, SelectionResult

if TYPE_CHECKING:
    from sglang.srt.layers.kse.config import KSEConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@register_policy("quest")
class QuestPolicy(SparsityPolicy):
    """Page-level bounding-box scoring with per-layer frequency."""

    supports_all_layers_batch = True
    supports_cg_variant = True
    supports_q_capture = True
    supports_all_layers_complete = True

    def __init__(self, config: KSEConfig, device: torch.device):
        self.config = config
        self.device = device
        self.page_size = config.page_size
        self.token_budget_ratio = config.policy_kwargs.get("token_budget_ratio", 0.3)
        self.dense_layers = config.dense_layers
        self.num_recent_pages = config.policy_kwargs.get("num_recent_pages", 4)
        self.min_seq_len = config.min_seq_len

        # Per-layer bounding-box buffers, lazily allocated.
        # Keyed by layer_id → tensor of shape [pool_size, num_kv_heads, head_dim]
        self._page_k_min: Dict[int, torch.Tensor] = {}
        self._page_k_max: Dict[int, torch.Tensor] = {}

        # Contiguous storage: [num_layers, pool_pages, H_kv, D]
        # Lazily allocated; dict entries become views into this.
        self._page_k_min_all: Optional[torch.Tensor] = None
        self._page_k_max_all: Optional[torch.Tensor] = None
        self._start_layer: int = -1
        self._num_layers: int = 0
        self._pool_pages: int = 0

    # -- SparsityPolicy interface -----------------------------------------

    def _layer_budget_ratio(self, layer_id: int) -> float:
        if self.dense_layers > 0 and self._start_layer >= 0:
            layer_idx = layer_id - self._start_layer
            if layer_idx < self.dense_layers:
                return 1.0
        return self.token_budget_ratio

    def granularity(self) -> Granularity:
        return Granularity.PAGE

    def frequency(self) -> Frequency:
        return Frequency.PER_LAYER

    def on_prefill_complete(
        self,
        layer_id: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        """Compute per-page key bounding boxes from the prefill KV cache."""
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        batch_size = req_pool_indices.shape[0]
        if batch_size == 0:
            return

        num_kv_heads = k_buffer.shape[1]
        head_dim = k_buffer.shape[2]
        self._ensure_buffers(layer_id, num_kv_heads, head_dim, k_buffer.shape[0])
        dtype = self._page_k_min[layer_id].dtype
        page_size = self.page_size

        num_complete_pages = seq_lens // page_size  # [bs]
        has_tail = (seq_lens % page_size) > 0  # [bs]
        max_complete = int(num_complete_pages.max().item())

        # --- Complete pages (batched) ---
        if max_complete > 0:
            # Token positions: [bs, max_complete * page_size]
            page_idx = torch.arange(max_complete, device=self.device)
            page_valid = page_idx.unsqueeze(0) < num_complete_pages.unsqueeze(1)
            offsets = torch.arange(page_size, device=self.device)
            # positions[i, p * page_size + k] = p * page_size + k
            positions = (
                page_idx.unsqueeze(1) * page_size + offsets.unsqueeze(0)
            ).reshape(-1).unsqueeze(0).expand(batch_size, -1)
            # validity: [bs, max_complete * page_size]
            tok_valid = (
                page_valid.unsqueeze(2)
                .expand(-1, -1, page_size)
                .reshape(batch_size, -1)
            )

            safe_pos = positions.clamp(min=0, max=req_to_token.shape[1] - 1).long()
            req_expanded = req_pool_indices.unsqueeze(1).expand_as(safe_pos)
            token_indices = req_to_token[req_expanded, safe_pos].long()

            # Physical page IDs: use first token of each page
            page_start_positions = (
                page_idx.unsqueeze(0) * page_size
            ).clamp(min=0, max=req_to_token.shape[1] - 1).long()
            page_req_expanded = req_pool_indices.unsqueeze(1).expand(
                -1, max_complete
            )
            phys_page_ids = (
                req_to_token[page_req_expanded, page_start_positions].long()
                // page_size
            )

            # Gather keys: [bs, max_complete, page_size, H, D]
            keys = k_buffer[token_indices.reshape(-1)].view(
                batch_size, max_complete, page_size, num_kv_heads, head_dim
            )

            INF = torch.finfo(keys.dtype).max
            mask_5d = (
                page_valid.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            )  # [bs, max_complete, 1, 1, 1]
            page_k_min = (
                keys.masked_fill(~mask_5d, INF).amin(dim=2).to(dtype)
            )
            page_k_max = (
                keys.masked_fill(~mask_5d, -INF).amax(dim=2).to(dtype)
            )

            # Scatter to bounding box buffers
            valid_pages = page_valid.nonzero(as_tuple=False)  # [N, 2]: (batch, page)
            if valid_pages.shape[0] > 0:
                bi, pi = valid_pages[:, 0], valid_pages[:, 1]
                pids = phys_page_ids[bi, pi]
                self._page_k_min[layer_id][pids] = page_k_min[bi, pi]
                self._page_k_max[layer_id][pids] = page_k_max[bi, pi]

        # --- Tail pages (per-item, infrequent) ---
        tail_items = has_tail.nonzero(as_tuple=True)[0]
        for i in tail_items:
            ii = int(i.item())
            seq_len = int(seq_lens[ii].item())
            tail_start = int(num_complete_pages[ii].item()) * page_size
            if tail_start >= seq_len:
                continue
            req_idx = req_pool_indices[ii]
            tail_indices = req_to_token[req_idx, tail_start:seq_len].long()
            tail_keys = k_buffer[tail_indices]
            phys_page_id = tail_indices[0] // page_size
            self._page_k_min[layer_id][phys_page_id] = tail_keys.amin(dim=0).to(dtype)
            self._page_k_max[layer_id][phys_page_id] = tail_keys.amax(dim=0).to(dtype)

    def on_attention_complete(
        self,
        layer_id: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        """Incrementally update the bounding box of the last page."""
        if layer_id not in self._page_k_min:
            return

        req_to_token = forward_batch.req_to_token_pool.req_to_token
        bs = req_pool_indices.shape[0]
        page_size = self.page_size

        valid = seq_lens >= page_size
        if not valid.any():
            return

        # Last page token range for each item
        last_page_start = (seq_lens - 1) // page_size * page_size  # [bs]
        last_page_len = seq_lens - last_page_start  # [bs], 1..page_size
        max_page_len = int(last_page_len.max().item())

        # Token positions within last page: [bs, max_page_len]
        offsets = torch.arange(max_page_len, device=self.device).unsqueeze(0)
        positions = last_page_start.unsqueeze(1) + offsets
        tok_valid = (offsets < last_page_len.unsqueeze(1)) & valid.unsqueeze(1)

        # Gather token indices
        safe_pos = positions.clamp(min=0, max=req_to_token.shape[1] - 1).long()
        req_expanded = req_pool_indices.unsqueeze(1).expand(-1, max_page_len)
        token_indices = req_to_token[req_expanded, safe_pos].long()

        # Physical page IDs from first token of each last page
        first_pos = last_page_start.clamp(min=0, max=req_to_token.shape[1] - 1).long()
        phys_page_ids = req_to_token[req_pool_indices, first_pos].long() // page_size

        # Gather keys and compute masked min/max
        H, D = k_buffer.shape[1], k_buffer.shape[2]
        keys = k_buffer[token_indices.reshape(-1)].view(bs, max_page_len, H, D)

        dtype = self._page_k_min[layer_id].dtype
        INF = torch.finfo(keys.dtype).max
        mask_4d = tok_valid.unsqueeze(-1).unsqueeze(-1)
        k_min_cur = keys.masked_fill(~mask_4d, INF).amin(dim=1).to(dtype)
        k_max_cur = keys.masked_fill(~mask_4d, -INF).amax(dim=1).to(dtype)

        # Update bounding boxes for valid items
        vi = valid.nonzero(as_tuple=True)[0]
        pids = phys_page_ids[vi]
        self._page_k_min[layer_id][pids] = torch.minimum(
            self._page_k_min[layer_id][pids], k_min_cur[vi]
        )
        self._page_k_max[layer_id][pids] = torch.maximum(
            self._page_k_max[layer_id][pids], k_max_cur[vi]
        )

    def select(
        self,
        query: Optional[torch.Tensor],
        layer_id: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> SelectionResult:
        assert query is not None, "Quest requires the query tensor."

        bs = query.shape[0]
        if bs == 0:
            return SelectionResult(
                granularity=Granularity.PAGE,
                selected_indices=torch.zeros(0, 1, dtype=torch.int32, device=self.device),
                valid_lengths=torch.zeros(0, dtype=torch.int32, device=self.device),
                sparse_mask=torch.zeros(0, dtype=torch.bool, device=self.device),
            )

        req_to_token = forward_batch.req_to_token_pool.req_to_token
        page_size = self.page_size

        # Vectorized page counts and sparse mask
        total_pages = (seq_lens + page_size - 1) // page_size  # [bs]
        sparse_mask = (seq_lens >= self.min_seq_len) & (total_pages > 0)
        max_pages = int(total_pages.max().item())

        if max_pages == 0 or not sparse_mask.any():
            return SelectionResult(
                granularity=Granularity.PAGE,
                selected_indices=torch.zeros(bs, 1, dtype=torch.int32, device=self.device),
                valid_lengths=torch.zeros(bs, dtype=torch.int32, device=self.device),
                sparse_mask=sparse_mask,
            )

        # Build page_offsets: [bs, max_pages] = page_idx * page_size
        page_idx = torch.arange(max_pages, device=self.device)  # [max_pages]
        page_offsets = page_idx.unsqueeze(0) * page_size  # [1, max_pages]
        page_valid = page_idx.unsqueeze(0) < total_pages.unsqueeze(1)  # [bs, max_pages]

        # Gather physical page IDs for all batch items at once
        # page_offsets clamped to valid range for safe indexing
        safe_offsets = page_offsets.clamp(max=req_to_token.shape[1] - 1).long()
        req_idx_expanded = req_pool_indices.unsqueeze(1).expand(-1, max_pages)
        phys_slots = req_to_token[req_idx_expanded, safe_offsets].long()  # [bs, max_pages]
        phys_page_ids = phys_slots // page_size

        # Lookup bounding boxes: [bs, max_pages, H, D]
        flat_phys = phys_page_ids.reshape(-1)
        k_min_flat = self._page_k_min[layer_id][flat_phys]  # [bs*max_pages, H, D]
        k_max_flat = self._page_k_max[layer_id][flat_phys]
        num_kv_heads = k_min_flat.shape[1]
        head_dim = k_min_flat.shape[2]
        k_min_all = k_min_flat.view(bs, max_pages, num_kv_heads, head_dim)
        k_max_all = k_max_flat.view(bs, max_pages, num_kv_heads, head_dim)

        # GQA: average query heads that share the same KV head
        q = query  # [bs, num_q_heads, head_dim]
        num_q_heads = q.shape[1]
        if num_q_heads != num_kv_heads:
            heads_per_group = num_q_heads // num_kv_heads
            q = q.view(bs, num_kv_heads, heads_per_group, head_dim).mean(dim=2)

        # Bounding-box scores: [bs, max_pages]
        q_f = q.to(k_min_all.dtype).unsqueeze(1)  # [bs, 1, H, D]
        scores = torch.where(
            q_f >= 0,
            q_f * k_max_all,
            q_f * k_min_all,
        ).sum(dim=(-2, -1))  # [bs, max_pages]
        # Mask invalid pages with -inf so they're never selected
        scores = scores.masked_fill(~page_valid, float("-inf"))

        # Budgets per item: max(1, total_pages * ratio), clamped to total_pages
        ratio = self._layer_budget_ratio(layer_id)
        budgets = (total_pages.float() * ratio).clamp(min=1).int()
        budgets = torch.minimum(budgets, total_pages.int())
        max_budget = int(budgets.max().item())

        # Topk selection (padded): [bs, max_budget]
        topk_vals, topk_idx = scores.topk(min(max_budget, max_pages), dim=1)

        # Build selection mask: [bs, max_pages]
        selected_mask = torch.zeros(bs, max_pages, dtype=torch.bool, device=self.device)
        # Mark topk pages (only up to each item's budget)
        budget_mask = torch.arange(topk_idx.shape[1], device=self.device).unsqueeze(0) < budgets.unsqueeze(1)
        selected_mask.scatter_(1, topk_idx, budget_mask)

        # Mark recent pages
        for_recent = torch.arange(max_pages, device=self.device).unsqueeze(0)
        recent_start = (total_pages - self.num_recent_pages).clamp(min=0).unsqueeze(1)
        recent_mask = (for_recent >= recent_start) & page_valid
        selected_mask = selected_mask | recent_mask

        # Apply sparse mask: non-sparse items get no selection
        selected_mask = selected_mask & sparse_mask.unsqueeze(1)

        # Extract sorted selected indices per item
        valid_lengths = selected_mask.sum(dim=1).int()  # [bs]
        max_sel = max(int(valid_lengths.max().item()), 1)

        # Use argsort on the mask to get sorted selected indices packed to the left
        sort_key = (~selected_mask).int()  # 0 for selected, 1 for not
        sorted_indices = sort_key.argsort(dim=1, stable=True)  # selected first
        indices_tensor = sorted_indices[:, :max_sel].int()

        return SelectionResult(
            granularity=Granularity.PAGE,
            selected_indices=indices_tensor,
            valid_lengths=valid_lengths,
            sparse_mask=sparse_mask,
        )

    def select_all_layers(
        self,
        cached_queries: dict,
        layer_ids: list,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> dict:
        """Batch-compute page selections for all layers using cached queries.

        Computes common operations (page offsets, physical IDs, budgets,
        recent mask) once and reuses them across layers. Only bounding box
        lookup and scoring are per-layer.
        """
        if not layer_ids:
            return {}

        bs = seq_lens.shape[0]
        if bs == 0:
            empty = SelectionResult(
                granularity=Granularity.PAGE,
                selected_indices=torch.zeros(0, 1, dtype=torch.int32, device=self.device),
                valid_lengths=torch.zeros(0, dtype=torch.int32, device=self.device),
                sparse_mask=torch.zeros(0, dtype=torch.bool, device=self.device),
            )
            return {lid: empty for lid in layer_ids}

        req_to_token = forward_batch.req_to_token_pool.req_to_token
        page_size = self.page_size

        # --- Common ops (computed once) ---
        total_pages = (seq_lens + page_size - 1) // page_size
        sparse_mask = (seq_lens >= self.min_seq_len) & (total_pages > 0)
        max_pages = int(total_pages.max().item())

        if max_pages == 0 or not sparse_mask.any():
            empty = SelectionResult(
                granularity=Granularity.PAGE,
                selected_indices=torch.zeros(bs, 1, dtype=torch.int32, device=self.device),
                valid_lengths=torch.zeros(bs, dtype=torch.int32, device=self.device),
                sparse_mask=sparse_mask,
            )
            return {lid: empty for lid in layer_ids}

        page_idx = torch.arange(max_pages, device=self.device)
        page_offsets = page_idx.unsqueeze(0) * page_size
        page_valid = page_idx.unsqueeze(0) < total_pages.unsqueeze(1)

        safe_offsets = page_offsets.clamp(max=req_to_token.shape[1] - 1).long()
        req_idx_expanded = req_pool_indices.unsqueeze(1).expand(-1, max_pages)
        phys_slots = req_to_token[req_idx_expanded, safe_offsets].long()
        phys_page_ids = phys_slots // page_size
        flat_phys = phys_page_ids.reshape(-1)

        ratios = torch.full(
            (len(layer_ids),), self.token_budget_ratio, device=self.device
        )
        if self.dense_layers > 0:
            n_dense = min(self.dense_layers, len(layer_ids))
            ratios[:n_dense] = 1.0

        budgets = (
            total_pages.float().unsqueeze(0) * ratios.unsqueeze(1)
        ).clamp(min=1).int()
        budgets = torch.minimum(budgets, total_pages.int().unsqueeze(0))
        max_budget = int(budgets.max().item())
        topk_k = min(max_budget, max_pages)

        for_recent = torch.arange(max_pages, device=self.device).unsqueeze(0)
        recent_start = (total_pages - self.num_recent_pages).clamp(min=0).unsqueeze(1)
        recent_mask = (for_recent >= recent_start) & page_valid

        budget_mask_range = torch.arange(topk_k, device=self.device)
        selected_mask = torch.zeros(bs, max_pages, dtype=torch.bool, device=self.device)
        sparse_mask_2d = sparse_mask.unsqueeze(1)

        first_layer = layer_ids[0]
        sample_k = self._page_k_min[first_layer]
        num_kv_heads = sample_k.shape[1]
        head_dim = sample_k.shape[2]
        bb_dtype = sample_k.dtype
        num_layers = len(layer_ids)

        # --- Stacked scoring: batch all layers in one set of GPU ops ---
        stacked_k_min = torch.stack([
            self._page_k_min[lid][flat_phys].view(
                bs, max_pages, num_kv_heads, head_dim
            )
            for lid in layer_ids
        ])  # [L, bs, max_pages, H, D]
        stacked_k_max = torch.stack([
            self._page_k_max[lid][flat_phys].view(
                bs, max_pages, num_kv_heads, head_dim
            )
            for lid in layer_ids
        ])

        stacked_q = torch.stack([cached_queries[lid] for lid in layer_ids])
        num_q_heads = stacked_q.shape[2]
        if num_q_heads != num_kv_heads:
            heads_per_group = num_q_heads // num_kv_heads
            stacked_q = stacked_q.view(
                num_layers, bs, num_kv_heads, heads_per_group, head_dim
            ).mean(dim=3)

        q_f = stacked_q.to(bb_dtype).unsqueeze(2)  # [L, bs, 1, H, D]
        scores = torch.where(
            q_f >= 0, q_f * stacked_k_max, q_f * stacked_k_min
        ).sum(dim=(-2, -1))  # [L, bs, max_pages]
        scores = scores.masked_fill(~page_valid.unsqueeze(0), float("-inf"))

        _, topk_idx = scores.topk(topk_k, dim=2)  # [L, bs, topk_k]

        budget_mask = (
            budget_mask_range.unsqueeze(0).unsqueeze(0)
            < budgets.unsqueeze(2)
        )  # [num_layers, bs, topk_k]
        all_selected = torch.zeros(
            num_layers, bs, max_pages, dtype=torch.bool, device=self.device
        )
        all_selected.scatter_(2, topk_idx, budget_mask)
        all_selected |= recent_mask.unsqueeze(0)
        all_selected &= sparse_mask_2d.unsqueeze(0)

        all_valid_lengths = all_selected.sum(dim=2).int()  # [L, bs]
        max_sel = max(int(all_valid_lengths.max().item()), 1)

        sort_key = (~all_selected).int()
        sorted_indices = sort_key.argsort(dim=2, stable=True)
        all_indices = sorted_indices[:, :, :max_sel].int()  # [L, bs, max_sel]

        results = {}
        for i, lid in enumerate(layer_ids):
            results[lid] = SelectionResult(
                granularity=Granularity.PAGE,
                selected_indices=all_indices[i],
                valid_lengths=all_valid_lengths[i],
                sparse_mask=sparse_mask,
            )

        return results

    def select_all_layers_cg(
        self,
        stacked_queries: torch.Tensor,
        layer_ids: list,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: ForwardBatch,
        max_pages_hint: int,
        max_budget_hint: int,
    ) -> tuple:
        """CG-optimized variant: uses contiguous bbox storage, no .item() syncs.

        Returns (all_indices, all_valid_lengths, sparse_mask) tensors directly.
        """
        bs = seq_lens.shape[0]
        num_layers = len(layer_ids)

        if bs == 0 or not layer_ids:
            return (
                torch.zeros(num_layers, 0, 1, dtype=torch.int32, device=self.device),
                torch.zeros(num_layers, 0, dtype=torch.int32, device=self.device),
                torch.zeros(0, dtype=torch.bool, device=self.device),
            )

        req_to_token = forward_batch.req_to_token_pool.req_to_token
        page_size = self.page_size
        max_pages = max_pages_hint

        total_pages = (seq_lens + page_size - 1) // page_size
        sparse_mask = (seq_lens >= self.min_seq_len) & (total_pages > 0)

        if not sparse_mask.any():
            return (
                torch.zeros(num_layers, bs, 1, dtype=torch.int32, device=self.device),
                torch.zeros(num_layers, bs, dtype=torch.int32, device=self.device),
                sparse_mask,
            )

        page_idx = torch.arange(max_pages, device=self.device)
        page_offsets = page_idx.unsqueeze(0) * page_size
        page_valid = page_idx.unsqueeze(0) < total_pages.unsqueeze(1)

        safe_offsets = page_offsets.clamp(max=req_to_token.shape[1] - 1).long()
        req_idx_expanded = req_pool_indices.unsqueeze(1).expand(-1, max_pages)
        phys_slots = req_to_token[req_idx_expanded, safe_offsets].long()
        phys_page_ids = phys_slots // page_size
        flat_phys = phys_page_ids.reshape(-1)

        ratios = torch.full(
            (num_layers,), self.token_budget_ratio, device=self.device
        )
        if self.dense_layers > 0:
            n_dense = min(self.dense_layers, num_layers)
            ratios[:n_dense] = 1.0

        budgets = (
            total_pages.float().unsqueeze(0) * ratios.unsqueeze(1)
        ).clamp(min=1).int()
        budgets = torch.minimum(budgets, total_pages.int().unsqueeze(0))
        max_budget = int(budgets.max().item())
        topk_k = min(max_budget, max_pages)

        for_recent = torch.arange(max_pages, device=self.device).unsqueeze(0)
        recent_start = (total_pages - self.num_recent_pages).clamp(min=0).unsqueeze(1)
        recent_mask = (for_recent >= recent_start) & page_valid

        budget_mask_range = torch.arange(topk_k, device=self.device)
        sparse_mask_2d = sparse_mask.unsqueeze(1)

        # Contiguous bbox gather — no dict lookup, no torch.stack
        start_idx = layer_ids[0] - self._start_layer
        stacked_k_min = self._page_k_min_all[
            start_idx : start_idx + num_layers
        ][:, flat_phys].view(num_layers, bs, max_pages, -1, self._page_k_min_all.shape[3])
        stacked_k_max = self._page_k_max_all[
            start_idx : start_idx + num_layers
        ][:, flat_phys].view(num_layers, bs, max_pages, -1, self._page_k_max_all.shape[3])

        num_kv_heads = stacked_k_min.shape[3]
        head_dim = stacked_k_min.shape[4]
        bb_dtype = stacked_k_min.dtype

        # stacked_queries: [L, bs, H_kv, D] (already GQA-averaged by controller)
        q_f = stacked_queries.to(bb_dtype).unsqueeze(2)  # [L, bs, 1, H, D]
        scores = torch.where(
            q_f >= 0, q_f * stacked_k_max, q_f * stacked_k_min
        ).sum(dim=(-2, -1))  # [L, bs, max_pages]
        scores = scores.masked_fill(~page_valid.unsqueeze(0), float("-inf"))

        _, topk_idx = scores.topk(topk_k, dim=2)  # [L, bs, topk_k]

        budget_mask = (
            budget_mask_range.unsqueeze(0).unsqueeze(0)
            < budgets.unsqueeze(2)
        )  # [num_layers, bs, topk_k]
        all_selected = torch.zeros(
            num_layers, bs, max_pages, dtype=torch.bool, device=self.device
        )
        all_selected.scatter_(2, topk_idx, budget_mask)
        all_selected |= recent_mask.unsqueeze(0)
        all_selected &= sparse_mask_2d.unsqueeze(0)

        all_valid_lengths = all_selected.sum(dim=2).int()  # [L, bs]
        max_sel = topk_k + self.num_recent_pages

        sort_key = (~all_selected).int()
        sorted_indices = sort_key.argsort(dim=2, stable=True)
        all_indices = sorted_indices[:, :, :max_sel].int()  # [L, bs, max_sel]

        return (all_indices, all_valid_lengths, sparse_mask)

    def on_all_layers_complete(
        self,
        layer_ids: list,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: ForwardBatch,
        token_to_kv_pool,
    ) -> None:
        """Batch update bounding boxes for all layers' last pages."""
        bs = req_pool_indices.shape[0]
        page_size = self.page_size
        req_to_token = forward_batch.req_to_token_pool.req_to_token

        valid = seq_lens >= page_size
        if not valid.any():
            return

        last_page_start = (seq_lens - 1) // page_size * page_size
        last_page_len = seq_lens - last_page_start
        max_page_len = int(last_page_len.max().item())

        offsets = torch.arange(max_page_len, device=self.device).unsqueeze(0)
        positions = last_page_start.unsqueeze(1) + offsets
        tok_valid = (offsets < last_page_len.unsqueeze(1)) & valid.unsqueeze(1)

        safe_pos = positions.clamp(min=0, max=req_to_token.shape[1] - 1).long()
        req_expanded = req_pool_indices.unsqueeze(1).expand(-1, max_page_len)
        token_indices = req_to_token[req_expanded, safe_pos].long()

        first_pos = last_page_start.clamp(min=0, max=req_to_token.shape[1] - 1).long()
        phys_page_ids = req_to_token[req_pool_indices, first_pos].long() // page_size

        vi = valid.nonzero(as_tuple=True)[0]
        pids = phys_page_ids[vi]
        mask_4d = tok_valid.unsqueeze(-1).unsqueeze(-1)

        for layer_id in layer_ids:
            if layer_id not in self._page_k_min:
                continue
            k_buffer = token_to_kv_pool.get_key_buffer(layer_id)
            H, D = k_buffer.shape[1], k_buffer.shape[2]
            keys = k_buffer[token_indices.reshape(-1)].view(bs, max_page_len, H, D)

            dtype = self._page_k_min[layer_id].dtype
            INF = torch.finfo(keys.dtype).max
            k_min_cur = keys.masked_fill(~mask_4d, INF).amin(dim=1).to(dtype)
            k_max_cur = keys.masked_fill(~mask_4d, -INF).amax(dim=1).to(dtype)

            self._page_k_min[layer_id][pids] = torch.minimum(
                self._page_k_min[layer_id][pids], k_min_cur[vi]
            )
            self._page_k_max[layer_id][pids] = torch.maximum(
                self._page_k_max[layer_id][pids], k_max_cur[vi]
            )

    # -- helpers ----------------------------------------------------------

    def init_contiguous_buffers(
        self, start_layer: int, end_layer: int,
        num_kv_heads: int, head_dim: int, pool_size: int,
    ) -> None:
        """Pre-allocate contiguous 4D bbox tensors for all layers."""
        if self._page_k_min_all is not None:
            return
        num_layers = end_layer - start_layer
        pool_pages = (pool_size + self.page_size - 1) // self.page_size
        self._start_layer = start_layer
        self._num_layers = num_layers
        self._pool_pages = pool_pages
        self._page_k_min_all = torch.zeros(
            num_layers, pool_pages, num_kv_heads, head_dim,
            dtype=torch.float32, device=self.device,
        )
        self._page_k_max_all = torch.zeros(
            num_layers, pool_pages, num_kv_heads, head_dim,
            dtype=torch.float32, device=self.device,
        )
        # Copy existing prefill data from dict-allocated tensors
        for i in range(num_layers):
            lid = start_layer + i
            if lid in self._page_k_min:
                old_min = self._page_k_min[lid]
                old_max = self._page_k_max[lid]
                n = min(old_min.shape[0], pool_pages)
                self._page_k_min_all[i, :n] = old_min[:n]
                self._page_k_max_all[i, :n] = old_max[:n]
            self._page_k_min[lid] = self._page_k_min_all[i]
            self._page_k_max[lid] = self._page_k_max_all[i]

    def _ensure_buffers(
        self, layer_id: int, num_kv_heads: int, head_dim: int,
        pool_size: int = 0,
    ) -> None:
        if layer_id in self._page_k_min:
            return
        if pool_size > 0:
            pool_pages = (pool_size + self.page_size - 1) // self.page_size
        else:
            pool_pages = self.config.policy_kwargs.get("max_pool_pages", 2048)
        if self._page_k_min_all is not None:
            layer_idx = layer_id - self._start_layer
            assert 0 <= layer_idx < self._num_layers
            self._page_k_min[layer_id] = self._page_k_min_all[layer_idx]
            self._page_k_max[layer_id] = self._page_k_max_all[layer_idx]
            return
        self._page_k_min[layer_id] = torch.zeros(
            pool_pages, num_kv_heads, head_dim,
            dtype=torch.float32, device=self.device,
        )
        self._page_k_max[layer_id] = torch.zeros(
            pool_pages, num_kv_heads, head_dim,
            dtype=torch.float32, device=self.device,
        )
