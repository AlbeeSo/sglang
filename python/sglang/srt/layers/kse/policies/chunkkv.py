"""ChunkKV — Query-aware chunk-level prefill compression.

ChunkKV scores KV cache chunks (page-sized groups of tokens) using the
observation queries from the end of prefill, then selects the most
important chunks.  During decode, only selected chunks are visible to
the attention kernel — no re-scoring is needed.

Scoring:  Q_obs × K^T / sqrt(d), averaged across observation tokens
and GQA-grouped heads, then summed within each chunk.

The policy uses PER_STEP frequency so that recent pages (covering
newly decoded tokens) can be included dynamically each decode step.
The one-time scoring happens during ``on_prefill_complete``; subsequent
``select()`` calls return the cached base selection merged with the
current recent-page set — zero scoring overhead during decode.

Reference: Xu et al., "ChunkKV: Semantic-Preserving KV Cache
Compression for Efficient Long-Context LLM Inference", 2025.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Set

import torch

from sglang.srt.layers.kse.base_policy import SparsityPolicy
from sglang.srt.layers.kse.registry import register_policy
from sglang.srt.layers.kse.types import (
    Frequency,
    Granularity,
    RetentionPolicy,
    SelectionResult,
)

if TYPE_CHECKING:
    from sglang.srt.layers.kse.config import KSEConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


@register_policy("chunkkv")
class ChunkKVPolicy(SparsityPolicy):
    """Chunk-level prefill compression with zero decode overhead."""

    supports_cuda_graph = True
    supports_q_capture = True

    def __init__(self, config: KSEConfig, device: torch.device):
        self.config = config
        self.device = device
        self.page_size = config.page_size
        self.budget_ratio = config.policy_kwargs.get("token_budget_ratio", 0.3)
        self.num_recent_pages = config.policy_kwargs.get("num_recent_pages", 4)
        self.obs_window = config.policy_kwargs.get("obs_window", 32)
        self.min_seq_len = config.min_seq_len

        self._extend_q_obs: Dict[int, torch.Tensor] = {}
        self._chunk_scores_accum: Dict[int, torch.Tensor] = {}
        self._layers_scored: Dict[int, int] = {}
        self._base_page_indices: Dict[int, List[int]] = {}
        self._prefill_num_pages: Dict[int, int] = {}
        self._eviction_done: Set[int] = set()

    def granularity(self) -> Granularity:
        return Granularity.PAGE

    def frequency(self) -> Frequency:
        return Frequency.PER_STEP

    def select(
        self,
        query: Optional[torch.Tensor],
        layer_id: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> SelectionResult:
        bs = seq_lens.shape[0]
        for i in range(bs):
            req_key = int(req_pool_indices[i].item())
            if req_key in self._chunk_scores_accum and req_key not in self._base_page_indices:
                self._finalize_request(req_key, int(seq_lens[i].item()))
        return self._get_current_selection(req_pool_indices, seq_lens)

    def on_prefill_complete(
        self,
        layer_id: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:
        q_obs = self._extend_q_obs.get(layer_id)
        if q_obs is None:
            return
        scored_keys = self._score_chunks(
            layer_id, q_obs, k_buffer, req_pool_indices, seq_lens, forward_batch
        )
        for rk in scored_keys:
            self._layers_scored[rk] = self._layers_scored.get(rk, 0) + 1

    def on_request_end(self, req) -> None:
        req_key = getattr(req, "req_pool_idx", None)
        if req_key is not None:
            req_key = int(req_key)
            self._chunk_scores_accum.pop(req_key, None)
            self._base_page_indices.pop(req_key, None)
            self._prefill_num_pages.pop(req_key, None)
            self._layers_scored.pop(req_key, None)
            self._eviction_done.discard(req_key)

    def retention_policy(self) -> RetentionPolicy:
        return RetentionPolicy.EVICT

    def eviction_candidates(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: "ForwardBatch",
    ) -> Optional[list]:
        page_size = self.page_size
        candidates = []
        for i in range(req_pool_indices.shape[0]):
            req_key = int(req_pool_indices[i].item())
            if req_key in self._eviction_done:
                candidates.append(None)
                continue
            if req_key not in self._base_page_indices:
                candidates.append(None)
                continue
            sl = int(seq_lens[i].item())
            total_pages = (sl + page_size - 1) // page_size
            selected_pages = set(self._base_page_indices[req_key])
            evicted_tokens = []
            for p in range(total_pages):
                if p not in selected_pages:
                    start = p * page_size
                    end = min(start + page_size, sl)
                    evicted_tokens.extend(range(start, end))
            if evicted_tokens:
                candidates.append(
                    torch.tensor(evicted_tokens, dtype=torch.int64, device=self.device)
                )
            else:
                candidates.append(None)
        return candidates

    def on_compress_complete(
        self,
        req_pool_idx: int,
        new_committed_len: int,
        num_base_pages: int,
    ) -> None:
        self._base_page_indices[req_pool_idx] = list(range(num_base_pages))
        self._prefill_num_pages[req_pool_idx] = num_base_pages
        self._eviction_done.add(req_pool_idx)

    def capture_extend_query(
        self, layer_id: int, q: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        """Save the last obs_window queries from extend for chunk scoring.

        Called from the attention backend's forward() extend path.

        Args:
            layer_id: Current layer index.
            q: Packed queries [total_tokens, num_q_heads * head_dim].
            forward_batch: Contains per-request extend lengths.
        """
        if forward_batch.extend_seq_lens_cpu is None:
            return
        batch_size = len(forward_batch.extend_seq_lens_cpu)
        obs_window = self.obs_window

        q_obs_list = []
        offset = 0
        actual_obs_lens = []
        for i in range(batch_size):
            ext_len = forward_batch.extend_seq_lens_cpu[i]
            obs_len = min(obs_window, ext_len)
            start = offset + ext_len - obs_len
            end = offset + ext_len
            q_obs_list.append(q[start:end])
            actual_obs_lens.append(obs_len)
            offset += ext_len

        max_obs = max(actual_obs_lens) if actual_obs_lens else 0
        if max_obs == 0:
            return

        padded = torch.zeros(
            batch_size, max_obs, q.shape[1], device=q.device, dtype=q.dtype
        )
        for i, t in enumerate(q_obs_list):
            padded[i, : t.shape[0]] = t

        self._extend_q_obs[layer_id] = padded

    def _score_chunks(
        self,
        layer_id: int,
        q_obs: torch.Tensor,
        k_buffer: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> List[int]:
        """Score chunks using Q_obs × K^T for one layer. Returns scored req_keys."""
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        batch_size = req_pool_indices.shape[0]
        num_kv_heads = k_buffer.shape[1]
        head_dim = k_buffer.shape[2]
        page_size = self.page_size
        scored_keys: List[int] = []

        for i in range(batch_size):
            seq_len = int(seq_lens[i].item())
            if seq_len < self.min_seq_len:
                continue

            req_idx = req_pool_indices[i]
            req_key = int(req_idx.item())
            token_indices = req_to_token[req_idx, :seq_len]
            k = k_buffer[token_indices]

            q_i = q_obs[i]
            obs_len = min(q_i.shape[0], self.obs_window)
            q_i = q_i[:obs_len]

            num_q_heads = q_i.shape[1] // head_dim
            q_i = q_i.view(obs_len, num_q_heads, head_dim)

            if num_q_heads > num_kv_heads:
                gqa_ratio = num_q_heads // num_kv_heads
                q_grouped = q_i.view(obs_len, num_kv_heads, gqa_ratio, head_dim)
                q_grouped = q_grouped.mean(dim=2)
            else:
                q_grouped = q_i

            scale = head_dim**-0.5
            scores = torch.einsum("ohd,shd->os", q_grouped.float(), k.float()) * scale
            token_scores = scores.mean(dim=0)

            num_chunks = (seq_len + page_size - 1) // page_size
            padded_len = num_chunks * page_size
            padded_scores = torch.zeros(padded_len, device=self.device)
            padded_scores[:seq_len] = token_scores
            chunk_scores = padded_scores.view(num_chunks, page_size).sum(dim=1)

            if req_key not in self._chunk_scores_accum:
                self._chunk_scores_accum[req_key] = chunk_scores
            elif self._chunk_scores_accum[req_key].shape[0] != chunk_scores.shape[0]:
                # Chunked prefill: new chunk has different seq_len, restart scoring
                self._chunk_scores_accum[req_key] = chunk_scores
                self._layers_scored[req_key] = 0
            else:
                self._chunk_scores_accum[req_key] = (
                    self._chunk_scores_accum[req_key] + chunk_scores
                )
            scored_keys.append(req_key)

        return scored_keys

    def _finalize_request(self, req_key: int, seq_len: int) -> None:
        """Average scores across layers and select top-k chunks for one request."""
        if req_key not in self._chunk_scores_accum:
            return
        num_layers = self._layers_scored.get(req_key, 1)
        scores = self._chunk_scores_accum[req_key] / num_layers
        num_chunks = scores.shape[0]
        num_budget = max(1, int(self.budget_ratio * num_chunks))
        num_recent = min(self.num_recent_pages, num_chunks)

        recent_pages = set(range(num_chunks - num_recent, num_chunks))
        non_recent_budget = max(0, num_budget - num_recent)
        if non_recent_budget > 0 and num_chunks > num_recent:
            non_recent_scores = scores[: num_chunks - num_recent]
            k = min(non_recent_budget, non_recent_scores.shape[0])
            _, topk_idx = torch.topk(non_recent_scores, k)
            selected_non_recent = set(topk_idx.tolist())
        else:
            selected_non_recent = set()

        all_selected = sorted(recent_pages | selected_non_recent)
        self._base_page_indices[req_key] = all_selected
        self._prefill_num_pages[req_key] = num_chunks
        del self._chunk_scores_accum[req_key]
        self._layers_scored.pop(req_key, None)
        logger.info(
            "ChunkKV: req %d selected %d/%d pages (%.1f%%) across %d layers",
            req_key,
            len(all_selected),
            num_chunks,
            100.0 * len(all_selected) / num_chunks,
            num_layers,
        )

    def _get_current_selection(
        self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
    ) -> SelectionResult:
        """Return base selection augmented with current recent pages."""
        bs = seq_lens.shape[0]
        page_size = self.page_size
        all_indices = []
        all_lengths = []
        sparse_flags = []

        for i in range(bs):
            req_key = int(req_pool_indices[i].item())
            sl = int(seq_lens[i].item())
            if sl < self.min_seq_len or req_key not in self._base_page_indices:
                all_indices.append(
                    torch.arange(
                        (sl + page_size - 1) // page_size,
                        dtype=torch.int32,
                        device=self.device,
                    )
                )
                n = (sl + page_size - 1) // page_size
                all_lengths.append(n)
                sparse_flags.append(False)
                continue

            current_num_pages = (sl + page_size - 1) // page_size
            num_recent = min(self.num_recent_pages, current_num_pages)
            recent = set(range(current_num_pages - num_recent, current_num_pages))
            base = set(self._base_page_indices[req_key])
            merged = sorted(base | recent)

            sel = torch.tensor(merged, dtype=torch.int32, device=self.device)
            all_indices.append(sel)
            all_lengths.append(len(merged))
            sparse_flags.append(True)

        max_sel = max(all_lengths) if all_lengths else 1
        indices_tensor = torch.full(
            (bs, max_sel), -1, dtype=torch.int32, device=self.device
        )
        lengths_tensor = torch.zeros(bs, dtype=torch.int32, device=self.device)

        for i, sel in enumerate(all_indices):
            n = all_lengths[i]
            indices_tensor[i, :n] = sel[:n]
            lengths_tensor[i] = n

        return SelectionResult(
            granularity=Granularity.PAGE,
            selected_indices=indices_tensor,
            valid_lengths=lengths_tensor,
            sparse_mask=torch.tensor(
                sparse_flags, dtype=torch.bool, device=self.device
            ),
        )

    def _make_dense_result(
        self, bs: int, seq_lens: torch.Tensor
    ) -> SelectionResult:
        """Return a no-op result that doesn't mask anything."""
        return SelectionResult(
            granularity=Granularity.PAGE,
            selected_indices=torch.zeros(
                bs, 1, dtype=torch.int32, device=self.device
            ),
            valid_lengths=torch.zeros(bs, dtype=torch.int32, device=self.device),
            sparse_mask=torch.zeros(bs, dtype=torch.bool, device=self.device),
        )
