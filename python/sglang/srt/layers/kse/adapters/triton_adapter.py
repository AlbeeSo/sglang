"""MetadataAdapter for the Triton attention backend.

The Triton backend uses CSR-format ``kv_indptr`` / ``kv_indices`` arrays.
This adapter rewrites those arrays so that only the selected KV entries
(token-level or page-level) appear in the index list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.layers.kse.base_adapter import MetadataAdapter
from sglang.srt.layers.kse.registry import register_adapter
from sglang.srt.layers.kse.types import Granularity, SelectionResult

if TYPE_CHECKING:
    from sglang.srt.layers.kse.config import KSEConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@register_adapter("triton")
class TritonAdapter(MetadataAdapter):
    """Rewrite ``kv_indptr`` / ``kv_indices`` for the Triton backend."""

    supports_apply_all_layers = True
    supports_cuda_graph = True

    def __init__(self, config: KSEConfig, device: torch.device):
        self.config = config
        self.device = device
        self._dense_kv_indptr: Optional[torch.Tensor] = None
        self._dense_kv_indices: Optional[torch.Tensor] = None

        self._page_offsets: Optional[torch.Tensor] = None
        self._layer_indptr_bufs: dict = {}
        self._layer_indices_bufs: dict = {}
        self._cuda_graph_mode: bool = False

    def save_dense_metadata(self, forward_metadata: Any) -> None:
        self._dense_kv_indptr = forward_metadata.kv_indptr.clone()
        self._dense_kv_indices = forward_metadata.kv_indices.clone()

    def apply(
        self,
        result: SelectionResult,
        forward_metadata: Any,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> Any:
        bs = result.selected_indices.shape[0]
        if bs == 0:
            return forward_metadata

        if result.granularity == Granularity.PAGE:
            return self._apply_page(result, forward_metadata, forward_batch)
        else:
            return self._apply_token(result, forward_metadata, forward_batch)

    def _apply_page(
        self,
        result: SelectionResult,
        forward_metadata: Any,
        forward_batch: ForwardBatch,
    ) -> Any:
        bs = result.selected_indices.shape[0]
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        page_size = self.config.page_size
        selected_indices = result.selected_indices  # [bs, max_sel]
        valid_lengths = result.valid_lengths  # [bs]
        sparse_mask = result.sparse_mask  # [bs]
        max_sel = selected_indices.shape[1]
        seq_lens = forward_batch.seq_lens[:bs]

        # Expand selected pages to token positions: [bs, max_sel, page_size]
        page_starts = selected_indices.long() * page_size  # [bs, max_sel]
        offsets = torch.arange(page_size, device=self.device)  # [page_size]
        token_positions = (
            page_starts.unsqueeze(2) + offsets.unsqueeze(0).unsqueeze(0)
        )  # [bs, max_sel, page_size]
        token_positions = token_positions.reshape(bs, max_sel * page_size)

        # Validity: page within valid_lengths AND token within seq_len
        page_valid = (
            torch.arange(max_sel, device=self.device).unsqueeze(0)
            < valid_lengths.unsqueeze(1)
        )  # [bs, max_sel]
        page_valid_expanded = (
            page_valid.unsqueeze(2)
            .expand(-1, -1, page_size)
            .reshape(bs, max_sel * page_size)
        )
        token_valid = token_positions < seq_lens.unsqueeze(1)
        valid_mask = page_valid_expanded & token_valid  # [bs, max_tokens]

        # Token counts: sparse items get counted from valid_mask, dense from original
        sparse_counts = valid_mask.sum(dim=1)  # [bs]
        dense_counts = self._dense_kv_indptr[1 : bs + 1] - self._dense_kv_indptr[:bs]
        token_counts = torch.where(sparse_mask, sparse_counts, dense_counts)

        # Build new indptr
        new_indptr = torch.zeros(
            bs + 1, dtype=self._dense_kv_indptr.dtype, device=self.device
        )
        new_indptr[1:] = torch.cumsum(token_counts, dim=0)
        total_tokens = int(new_indptr[-1].item())

        # Clamp positions for safe gather
        safe_positions = token_positions.clamp(min=0, max=req_to_token.shape[1] - 1)
        req_idx_expanded = (
            forward_batch.req_pool_indices[:bs]
            .unsqueeze(1)
            .expand(-1, max_sel * page_size)
        )
        all_phys = req_to_token[req_idx_expanded, safe_positions]

        # Pack valid entries per item
        idx_dtype = self._dense_kv_indices.dtype
        new_kv_indices = torch.empty(total_tokens, dtype=idx_dtype, device=self.device)

        for i in range(bs):
            out_start = int(new_indptr[i].item())
            count = int(token_counts[i].item())
            if count == 0:
                continue
            if not sparse_mask[i]:
                d_start = int(self._dense_kv_indptr[i].item())
                new_kv_indices[out_start : out_start + count] = (
                    self._dense_kv_indices[d_start : d_start + count]
                )
            else:
                phys = all_phys[i][valid_mask[i]]
                new_kv_indices[out_start : out_start + count] = phys.to(idx_dtype)

        forward_metadata.kv_indptr = new_indptr
        forward_metadata.kv_indices = new_kv_indices
        return forward_metadata

    def _apply_token(
        self,
        result: SelectionResult,
        forward_metadata: Any,
        forward_batch: ForwardBatch,
    ) -> Any:
        bs = result.selected_indices.shape[0]
        req_to_token = forward_batch.req_to_token_pool.req_to_token

        new_indices_list = []
        new_indptr = torch.zeros(
            bs + 1, dtype=self._dense_kv_indptr.dtype, device=self.device
        )

        for i in range(bs):
            if not result.sparse_mask[i]:
                start = self._dense_kv_indptr[i].item()
                end = self._dense_kv_indptr[i + 1].item()
                new_indices_list.append(self._dense_kv_indices[start:end])
                new_indptr[i + 1] = new_indptr[i] + (end - start)
                continue

            n_sel = result.valid_lengths[i].item()
            if n_sel == 0:
                new_indptr[i + 1] = new_indptr[i]
                continue

            sel = result.selected_indices[i, :n_sel].long()
            req_idx = forward_batch.req_pool_indices[i]
            phys = req_to_token[req_idx, sel]
            new_indices_list.append(phys.to(self._dense_kv_indices.dtype))
            new_indptr[i + 1] = new_indptr[i] + n_sel

        if new_indices_list:
            new_kv_indices = torch.cat(new_indices_list)
        else:
            new_kv_indices = torch.empty(
                0, dtype=self._dense_kv_indices.dtype, device=self.device
            )

        forward_metadata.kv_indptr = new_indptr
        forward_metadata.kv_indices = new_kv_indices
        return forward_metadata

    def apply_all_layers(
        self,
        results: dict,
        forward_batch: "ForwardBatch",
        layer_ids: list,
    ) -> dict:
        if not layer_ids:
            return {}

        first_result = results[layer_ids[0]]
        bs = first_result.selected_indices.shape[0]
        if bs == 0:
            return {}

        sparse_mask = first_result.sparse_mask
        if sparse_mask.all():
            return self._apply_all_layers_stacked(
                results, forward_batch, layer_ids
            )
        return self._apply_all_layers_loop(
            results, forward_batch, layer_ids
        )

    def _apply_all_layers_stacked(
        self,
        results: dict,
        forward_batch: "ForwardBatch",
        layer_ids: list,
    ) -> dict:
        """Vectorized path for all-sparse batch (any bs).

        Computes all layers × all requests in batch via GPU tensor ops,
        avoiding per-request Python loops and .item() syncs.
        """
        page_size = self.config.page_size
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        first_result = results[layer_ids[0]]
        bs = first_result.selected_indices.shape[0]
        seq_lens = forward_batch.seq_lens[:bs]
        req_pool_indices = forward_batch.req_pool_indices[:bs]
        idx_dtype = self._dense_kv_indices.dtype
        indptr_dtype = self._dense_kv_indptr.dtype
        max_req_slots = req_to_token.shape[1]
        num_layers = len(layer_ids)

        if self._page_offsets is None or self._page_offsets.shape[0] != page_size:
            self._page_offsets = torch.arange(page_size, device=self.device)

        max_sel_all = max(
            results[lid].selected_indices.shape[1] for lid in layer_ids
        )
        total_slots = max_sel_all * page_size

        # Stack selections: [num_layers, bs, max_sel]
        stacked_sel = torch.zeros(
            num_layers, bs, max_sel_all, dtype=torch.int32, device=self.device
        )
        stacked_vlen = torch.zeros(
            num_layers, bs, dtype=torch.int32, device=self.device
        )
        for i, lid in enumerate(layer_ids):
            r = results[lid]
            ms = r.selected_indices.shape[1]
            stacked_sel[i, :, :ms] = r.selected_indices[:bs, :ms]
            stacked_vlen[i, :] = r.valid_lengths[:bs]

        # Expand pages to token positions: [num_layers, bs, total_slots]
        page_starts = stacked_sel.long() * page_size
        token_positions = (
            page_starts.unsqueeze(3)
            + self._page_offsets.reshape(1, 1, 1, page_size)
        ).reshape(num_layers, bs, total_slots)

        # Validity mask: page within budget AND token within seq_len
        page_valid = (
            torch.arange(max_sel_all, device=self.device).reshape(1, 1, max_sel_all)
            < stacked_vlen.unsqueeze(2)
        )
        page_valid_exp = (
            page_valid.unsqueeze(3)
            .expand(-1, -1, -1, page_size)
            .reshape(num_layers, bs, total_slots)
        )
        token_valid = token_positions < seq_lens.reshape(1, bs, 1)
        valid_mask = page_valid_exp & token_valid

        # Gather physical indices: [num_layers, bs, total_slots]
        safe_positions = token_positions.clamp(min=0, max=max_req_slots - 1)
        req_idx_exp = req_pool_indices.reshape(1, bs, 1).expand(
            num_layers, -1, total_slots
        )
        all_phys = req_to_token[req_idx_exp, safe_positions]

        # Per-layer per-request token counts
        counts = valid_mask.sum(dim=2)  # [num_layers, bs]

        # Build per-layer CSR output
        all_kv = {}
        # Single CPU sync for all layer counts
        counts_cpu = counts.cpu()

        for i, lid in enumerate(layer_ids):
            layer_counts = counts_cpu[i]  # [bs] on CPU
            total_tokens = int(layer_counts.sum().item())

            indptr_buf = self._get_indptr_buf(lid, bs, indptr_dtype)
            indices_buf = self._get_indices_buf(lid, total_tokens, idx_dtype)
            indptr_buf[0] = 0
            indptr_buf[1 : bs + 1] = counts[i].cumsum(dim=0).to(indptr_dtype)

            if total_tokens > 0:
                # Compact valid physical indices for all requests in this layer
                layer_phys = all_phys[i]       # [bs, total_slots]
                layer_valid = valid_mask[i]     # [bs, total_slots]
                selected = layer_phys[layer_valid].to(idx_dtype)
                indices_buf[:total_tokens] = selected

            all_kv[lid] = (indptr_buf[: bs + 1], indices_buf)

        return all_kv

    def _apply_all_layers_loop(
        self,
        results: dict,
        forward_batch: "ForwardBatch",
        layer_ids: list,
    ) -> dict:
        page_size = self.config.page_size
        req_to_token = forward_batch.req_to_token_pool.req_to_token
        first_result = results[layer_ids[0]]
        bs = first_result.selected_indices.shape[0]
        seq_lens = forward_batch.seq_lens[:bs]
        req_pool_indices = forward_batch.req_pool_indices[:bs]
        sparse_mask = first_result.sparse_mask
        idx_dtype = self._dense_kv_indices.dtype
        indptr_dtype = self._dense_kv_indptr.dtype
        max_req_slots = req_to_token.shape[1]

        if self._page_offsets is None or self._page_offsets.shape[0] != page_size:
            self._page_offsets = torch.arange(page_size, device=self.device)

        dense_counts = self._dense_kv_indptr[1 : bs + 1] - self._dense_kv_indptr[:bs]

        all_kv = {}
        for layer_id in layer_ids:
            result = results[layer_id]
            selected_indices = result.selected_indices
            valid_lengths = result.valid_lengths
            max_sel = selected_indices.shape[1]
            total_slots = max_sel * page_size

            page_starts = selected_indices.long() * page_size
            token_positions = (
                page_starts.unsqueeze(2)
                + self._page_offsets.unsqueeze(0).unsqueeze(0)
            ).reshape(bs, total_slots)

            page_valid = (
                torch.arange(max_sel, device=self.device).unsqueeze(0)
                < valid_lengths.unsqueeze(1)
            )
            page_valid_expanded = (
                page_valid.unsqueeze(2)
                .expand(-1, -1, page_size)
                .reshape(bs, total_slots)
            )
            token_valid = token_positions < seq_lens.unsqueeze(1)
            valid_mask = page_valid_expanded & token_valid

            sparse_counts = valid_mask.sum(dim=1)
            token_counts = torch.where(sparse_mask, sparse_counts, dense_counts)

            safe_positions = token_positions.clamp(min=0, max=max_req_slots - 1)
            req_idx_expanded = req_pool_indices.unsqueeze(1).expand(
                -1, total_slots
            )
            all_phys = req_to_token[req_idx_expanded, safe_positions]

            indptr_buf = self._get_indptr_buf(layer_id, bs, indptr_dtype)
            indptr_buf[0] = 0
            indptr_buf[1 : bs + 1] = torch.cumsum(token_counts, dim=0)

            total_tokens = int(indptr_buf[bs].item())
            indices_buf = self._get_indices_buf(layer_id, total_tokens, idx_dtype)
            for i in range(bs):
                out_start = int(indptr_buf[i].item())
                count = int(token_counts[i].item())
                if count == 0:
                    continue
                if not sparse_mask[i]:
                    d_start = int(self._dense_kv_indptr[i].item())
                    indices_buf[out_start : out_start + count] = (
                        self._dense_kv_indices[d_start : d_start + count]
                    )
                else:
                    phys = all_phys[i][valid_mask[i]]
                    indices_buf[out_start : out_start + count] = phys.to(
                        idx_dtype
                    )

            all_kv[layer_id] = (indptr_buf[: bs + 1], indices_buf)

        return all_kv

    def init_cuda_graph_buffers(self, specs, device):
        """Allocate CSR-format per-layer CG buffers for Quest."""
        num_layers = specs["num_layers"]
        max_bs = specs["max_bs"]
        per_layer_size = specs["per_layer_size"]
        max_kv_splits = specs["max_kv_splits"]

        kv_indptr_flat = torch.zeros(
            num_layers, max_bs + 1, dtype=torch.int32, device=device
        )
        kv_indices_flat = torch.zeros(
            num_layers, per_layer_size, dtype=torch.int64, device=device
        )
        num_kv_splits_flat = torch.full(
            (num_layers, max_bs),
            max_kv_splits,
            dtype=torch.int32,
            device=device,
        )

        indptr_bufs = [kv_indptr_flat[i] for i in range(num_layers)]
        indices_bufs = [kv_indices_flat[i] for i in range(num_layers)]
        splits_bufs = [num_kv_splits_flat[i] for i in range(num_layers)]

        start = self.config.start_layer
        for i in range(num_layers):
            lid = start + i
            self._layer_indptr_bufs[lid] = indptr_bufs[i]
            self._layer_indices_bufs[lid] = indices_bufs[i]
        self._cuda_graph_mode = True

        return {
            "kv_indptr_flat": kv_indptr_flat,
            "kv_indices_flat": kv_indices_flat,
            "num_kv_splits_flat": num_kv_splits_flat,
            "kv_indptr_bufs": indptr_bufs,
            "kv_indices_bufs": indices_bufs,
            "num_kv_splits_bufs": splits_bufs,
        }

    def set_cuda_graph_buffers(
        self,
        layer_ids: list,
        indptr_bufs: list,
        indices_bufs: list,
    ) -> None:
        """Point internal buffers to backend's pre-allocated CG buffers."""
        for i, lid in enumerate(layer_ids):
            self._layer_indptr_bufs[lid] = indptr_bufs[i]
            self._layer_indices_bufs[lid] = indices_bufs[i]
        self._cuda_graph_mode = True

    def _get_indptr_buf(
        self, layer_id: int, bs: int, dtype: torch.dtype
    ) -> torch.Tensor:
        needed = bs + 1
        buf = self._layer_indptr_bufs.get(layer_id)
        if self._cuda_graph_mode and buf is not None:
            return buf
        if buf is None or buf.shape[0] < needed:
            self._layer_indptr_bufs[layer_id] = torch.zeros(
                needed, dtype=dtype, device=self.device
            )
        return self._layer_indptr_bufs[layer_id]

    def _get_indices_buf(
        self, layer_id: int, min_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        buf = self._layer_indices_bufs.get(layer_id)
        if self._cuda_graph_mode and buf is not None:
            return buf
        if buf is None or buf.shape[0] < min_size:
            alloc_size = max(min_size, 4096)
            self._layer_indices_bufs[layer_id] = torch.empty(
                alloc_size, dtype=dtype, device=self.device
            )
        return self._layer_indices_bufs[layer_id]

    def restore_dense_metadata(self, forward_metadata: Any) -> None:
        if self._dense_kv_indptr is not None:
            forward_metadata.kv_indptr = self._dense_kv_indptr
            forward_metadata.kv_indices = self._dense_kv_indices
