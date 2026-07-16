"""SwapInAdapter — MetadataAdapter that DMAs selected KV from CPU host pool.

Used with dynamic-selection policies (Quest) where non-selected KV is
temporarily unneeded and offloaded to CPU pinned memory.  Each decode
step, the policy's selected pages are DMA'd back via a pipelined
per-layer transfer, then CSR metadata is rewritten to point at the
device landing buffer.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from sglang.srt.layers.kse.base_adapter import MetadataAdapter
from sglang.srt.layers.kse.types import Granularity, SelectionResult

if TYPE_CHECKING:
    from sglang.srt.layers.kse.config import KSEConfig
    from sglang.srt.layers.kse.host_kv_manager import HostKVManager
    from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class SwapInAdapter(MetadataAdapter):
    """DMA selected KV from CPU → GPU device buffer slots, then rewrite CSR.

    The attention kernel reads from the same ``k_buffer``/``v_buffer`` as
    always — the device buffer slots are a reserved region within the main
    KV pool.  Only ``kv_indices`` changes to point at those slots.
    """

    def __init__(
        self,
        config: "KSEConfig",
        device: torch.device,
        host_kv_manager: "HostKVManager",
        device_pool: "KVCache",
        device_buffer_slots: torch.Tensor,
        req_to_token_pool: "ReqToTokenPool",
        kv_pool_allocator=None,
    ):
        self.config = config
        self.device = device
        self.host_kv_manager = host_kv_manager
        self.device_pool = device_pool
        self.req_to_token_pool = req_to_token_pool
        self.kv_pool_allocator = kv_pool_allocator

        # Dual buffers for pipeline: split device_buffer_slots in half
        half = device_buffer_slots.shape[0] // 2
        self._buf_a = device_buffer_slots[:half]
        self._buf_b = device_buffer_slots[half:]  # v3 double-buffering legacy; unused in v4 pipeline
        # Legacy accessor for non-pipeline path (uses buf_a)
        self.device_buffer_slots = self._buf_a

        # Pipeline state
        self._dma_stream = torch.cuda.Stream(device=device)
        self._dma_done_event = torch.cuda.Event()
        self._pipeline_active = False
        self._pipeline_buf_toggle = 0
        self._prefetch_launched_for: Optional[int] = None
        self._pre: Dict[int, Optional[dict]] = {}
        self._layer_id_to_idx: Dict[int, int] = {}
        self._layer_dma_events = [torch.cuda.Event() for _ in range(128)]
        self._bulk_dma_launched = False

        self._dense_kv_indptr: Optional[torch.Tensor] = None
        self._dense_kv_indices: Optional[torch.Tensor] = None

        # Per-request host mapping: req_pool_idx → [max_seq_len] int64 CPU
        # Maps logical position → host slot index
        self._host_req_to_token: Dict[int, torch.Tensor] = {}
        # Track current host seq_len per request
        self._host_seq_lens: Dict[int, int] = {}
        # Pending new-token host slot (allocated on first layer, reused for rest)
        self._pending_new_token_slots: Dict[int, int] = {}
        # Track offloaded prefill length per request (for GPU free bookkeeping)
        self._offloaded_prefill_len: Dict[int, int] = {}


    # ---- MetadataAdapter interface ----------------------------------------

    def save_dense_metadata(self, forward_metadata: Any) -> None:
        self._dense_kv_indptr = forward_metadata.kv_indptr.clone()
        self._dense_kv_indices = forward_metadata.kv_indices.clone()

    def apply(
        self,
        result: SelectionResult,
        forward_metadata: Any,
        forward_batch: "ForwardBatch",
        layer_id: int,
    ) -> Any:
        """DMA selected KV from host → device buffer, rewrite CSR metadata."""
        bs = result.selected_indices.shape[0]
        if bs == 0:
            return forward_metadata

        new_indices_list = []
        new_indptr = torch.zeros(
            bs + 1, dtype=self._dense_kv_indptr.dtype, device=self.device
        )
        buffer_offset = 0
        buffer_capacity = self.device_buffer_slots.shape[0]

        for i in range(bs):
            req_pool_idx = int(forward_batch.req_pool_indices[i].item())

            if not result.sparse_mask[i]:
                start = self._dense_kv_indptr[i].item()
                end = self._dense_kv_indptr[i + 1].item()
                new_indices_list.append(self._dense_kv_indices[start:end])
                new_indptr[i + 1] = new_indptr[i] + (end - start)
                continue

            n_sel_raw = int(result.valid_lengths[i].item())
            if n_sel_raw == 0:
                new_indptr[i + 1] = new_indptr[i]
                continue

            selected_raw = result.selected_indices[i, :n_sel_raw].long()

            sel_cpu, n_sel = self._expand_selection(
                selected_raw, n_sel_raw, result.granularity,
                int(forward_batch.seq_lens[i].item()),
            )

            if n_sel == 0:
                new_indptr[i + 1] = new_indptr[i]
                continue

            # Check device buffer capacity for this request
            if buffer_offset + n_sel > buffer_capacity:
                logger.warning(
                    "SwapIn: device buffer overflow (need %d, have %d), "
                    "falling back to dense for req %d",
                    buffer_offset + n_sel, buffer_capacity, req_pool_idx,
                )
                start = self._dense_kv_indptr[i].item()
                end = self._dense_kv_indptr[i + 1].item()
                new_indices_list.append(self._dense_kv_indices[start:end])
                new_indptr[i + 1] = new_indptr[i] + (end - start)
                continue

            host_mapping = self._host_req_to_token.get(req_pool_idx)
            if host_mapping is None:
                start = self._dense_kv_indptr[i].item()
                end = self._dense_kv_indptr[i + 1].item()
                new_indices_list.append(self._dense_kv_indices[start:end])
                new_indptr[i + 1] = new_indptr[i] + (end - start)
                continue

            host_len = self._host_seq_lens.get(req_pool_idx, 0)
            host_mask = sel_cpu < host_len
            on_host = sel_cpu[host_mask]
            on_device_mask = ~host_mask

            req_buffer = self.device_buffer_slots[buffer_offset : buffer_offset + n_sel]
            result_device_slots = req_buffer.clone()
            idx_dtype = self._dense_kv_indices.dtype

            if on_host.numel() > 0:
                host_slots = host_mapping[on_host]
                host_positions = torch.where(host_mask)[0]
                target_device_slots = req_buffer[host_positions.to(self.device)]
                device_k = self.device_pool.get_key_buffer(layer_id)
                device_v = self.device_pool.get_value_buffer(layer_id)
                self.host_kv_manager.load_to_device(
                    layer_id, host_slots, device_k, device_v,
                    target_device_slots,
                )

            if on_device_mask.any():
                device_positions = torch.where(on_device_mask)[0]
                device_logical = sel_cpu[on_device_mask]
                phys = self.req_to_token_pool.req_to_token[
                    req_pool_idx, device_logical.long()
                ].to(result_device_slots.dtype)
                result_device_slots[device_positions] = phys

            torch.cuda.current_stream().synchronize()

            buffer_offset += n_sel

            new_indices_list.append(result_device_slots.to(idx_dtype))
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

    def restore_dense_metadata(self, forward_metadata: Any) -> None:
        if self._dense_kv_indptr is not None:
            forward_metadata.kv_indptr = self._dense_kv_indptr
            forward_metadata.kv_indices = self._dense_kv_indices

    # ---- Pipeline DMA overlap --------------------------------------------

    def prepare_pipeline(
        self,
        results: Dict[int, "SelectionResult"],
        forward_batch: "ForwardBatch",
        layer_ids: list,
    ) -> None:
        """Pre-compute ALL per-layer DMA parameters and metadata for thin per-layer calls."""
        self._pipeline_active = True
        self._pipeline_buf_toggle = 0
        self._prefetch_launched_for = None
        self._pipeline_layer_ids = layer_ids
        self._layer_id_to_idx = {lid: idx for idx, lid in enumerate(layer_ids)}

        bs = forward_batch.seq_lens.shape[0]
        req_indices = [
            int(forward_batch.req_pool_indices[i].item()) for i in range(bs)
        ]
        idx_dtype = self._dense_kv_indices.dtype
        self._pre = {}

        sparse_layers = []
        for layer_id in layer_ids:
            result = results.get(layer_id)
            if result is None or result.selected_indices.shape[0] == 0:
                self._pre[layer_id] = None
            else:
                sparse_layers.append((layer_id, result))

        if sparse_layers and bs == 1 and sparse_layers[0][1].sparse_mask[0]:
            self._prepare_pipeline_bs1_batch(
                sparse_layers, forward_batch, req_indices, idx_dtype,
            )
        else:
            for layer_id, result in sparse_layers:
                self._prepare_pipeline_single_layer(
                    layer_id, result, forward_batch, req_indices, bs, idx_dtype,
                )

        for layer_id in layer_ids:
            if layer_id not in self._pre:
                self._pre[layer_id] = None

        evt_idx = 0
        with torch.cuda.stream(self._dma_stream):
            for layer_id in layer_ids:
                pre = self._pre.get(layer_id)
                if pre is None or pre['src'] is None:
                    continue
                self.host_kv_manager.load_to_device_precomputed(
                    layer_id, pre['src'], pre['dst_a'],
                    self.device_pool.get_key_buffer(layer_id),
                    self.device_pool.get_value_buffer(layer_id),
                )
                self._layer_dma_events[evt_idx].record(self._dma_stream)
                pre['_evt_idx'] = evt_idx
                evt_idx += 1
        self._bulk_dma_launched = True

    def _prepare_pipeline_bs1_batch(
        self, sparse_layers, forward_batch, req_indices, idx_dtype,
    ):
        """Batched prepare for bs=1: one GPU→CPU transfer for all layers."""
        rpi = req_indices[0]
        hmap = self._host_req_to_token.get(rpi)
        host_len = self._host_seq_lens.get(rpi, 0)
        seq_len = int(forward_batch.seq_lens[0].item())
        page_size = self.config.page_size

        first_result = sparse_layers[0][1]
        n_raw = int(first_result.valid_lengths[0].item())
        granularity = first_result.granularity

        n_layers = len(sparse_layers)
        all_sel_gpu = torch.stack([
            r.selected_indices[0, :n_raw].long() for _, r in sparse_layers
        ])
        all_sel_cpu = all_sel_gpu.cpu()

        if granularity == Granularity.PAGE:
            offsets = torch.arange(page_size, dtype=torch.long)
            all_expanded = (
                all_sel_cpu.unsqueeze(2) * page_size + offsets.unsqueeze(0).unsqueeze(0)
            ).reshape(n_layers, -1)
            mask = all_expanded < seq_len
            n_sel = int(mask[0].sum().item())
            all_tokens = all_expanded[:, :n_sel]
        else:
            all_tokens = all_sel_cpu
            n_sel = n_raw

        if hmap is None or host_len <= 0 or n_sel > self._buf_a.shape[0]:
            dense_indptr = self._dense_kv_indptr[:2].clone()
            s = int(self._dense_kv_indptr[0].item())
            e = int(self._dense_kv_indptr[1].item())
            dense_idx = self._dense_kv_indices[s:e]
            for layer_id, _ in sparse_layers:
                self._pre[layer_id] = {
                    'indptr': dense_indptr, 'idx_a': dense_idx,
                    'src': None, 'dst_a': None,
                }
            return

        all_on_host = (all_tokens < host_len).all()

        if all_on_host:
            shared_kv_idx = self._buf_a[:n_sel].to(idx_dtype)
            shared_indptr = torch.tensor(
                [0, n_sel], dtype=self._dense_kv_indptr.dtype, device=self.device,
            )
            shared_dst = self._buf_a[:n_sel].long()
            all_h_slots = hmap[all_tokens.flatten()].reshape(n_layers, n_sel)
            all_src_gpu = all_h_slots.long().to(self.device)
            for j, (layer_id, _) in enumerate(sparse_layers):
                self._pre[layer_id] = {
                    'indptr': shared_indptr,
                    'idx_a': shared_kv_idx,
                    'src': all_src_gpu[j],
                    'dst_a': shared_dst,
                }
        else:
            buf_a_slice = self._buf_a[:n_sel]
            for j, (layer_id, _) in enumerate(sparse_layers):
                sel_cpu = all_tokens[j]
                hmask = sel_cpu < host_len
                on_dev = ~hmask
                if on_dev.any():
                    a_res = buf_a_slice.clone()
                    dp = torch.where(on_dev)[0]
                    dl = sel_cpu[on_dev]
                    phys = self.req_to_token_pool.req_to_token[rpi, dl.long()]
                    a_res[dp] = phys.to(a_res.dtype)
                    kv_idx = a_res.to(idx_dtype)
                else:
                    kv_idx = buf_a_slice.to(idx_dtype)
                on_host = sel_cpu[hmask]
                if on_host.numel() > 0:
                    h_slots = hmap[on_host]
                    host_pos = torch.where(hmask)[0]
                    src = h_slots.long().to(self.device)
                    dst = self._buf_a[host_pos].long()
                else:
                    src = dst = None
                indptr = torch.tensor(
                    [0, n_sel], dtype=self._dense_kv_indptr.dtype, device=self.device,
                )
                self._pre[layer_id] = {
                    'indptr': indptr, 'idx_a': kv_idx,
                    'src': src, 'dst_a': dst,
                }

    def _prepare_pipeline_single_layer(
        self, layer_id, result, forward_batch, req_indices, bs, idx_dtype,
    ):
        """Fallback per-layer prepare for bs>1."""
        indices = []
        indptr = torch.zeros(
            bs + 1, dtype=self._dense_kv_indptr.dtype, device=self.device,
        )
        h_slots = []
        d_pos = []
        buf_off = 0

        for i in range(bs):
            if not result.sparse_mask[i]:
                s = self._dense_kv_indptr[i].item()
                e = self._dense_kv_indptr[i + 1].item()
                indices.append(self._dense_kv_indices[s:e])
                indptr[i + 1] = indptr[i] + (e - s)
                continue
            n_raw = int(result.valid_lengths[i].item())
            if n_raw == 0:
                indptr[i + 1] = indptr[i]
                continue
            sel_raw = result.selected_indices[i, :n_raw].long()
            sel_cpu, n_sel = self._expand_selection(
                sel_raw, n_raw, result.granularity,
                int(forward_batch.seq_lens[i].item()),
            )
            rpi = req_indices[i]
            hmap = self._host_req_to_token.get(rpi)
            if hmap is None or buf_off + n_sel > self._buf_a.shape[0]:
                s = self._dense_kv_indptr[i].item()
                e = self._dense_kv_indptr[i + 1].item()
                indices.append(self._dense_kv_indices[s:e])
                indptr[i + 1] = indptr[i] + (e - s)
                continue
            host_len = self._host_seq_lens.get(rpi, 0)
            hmask = sel_cpu < host_len
            on_host = sel_cpu[hmask]
            a_sl = self._buf_a[buf_off : buf_off + n_sel]
            on_dev = ~hmask
            if on_dev.any():
                a_res = a_sl.clone()
                dp = torch.where(on_dev)[0]
                dl = sel_cpu[on_dev]
                phys = self.req_to_token_pool.req_to_token[rpi, dl.long()]
                a_res[dp] = phys.to(a_res.dtype)
                indices.append(a_res.to(idx_dtype))
            else:
                indices.append(a_sl.to(idx_dtype))
            if on_host.numel() > 0:
                h_slots.append(hmap[on_host])
                d_pos.append(torch.where(hmask)[0] + buf_off)
            indptr[i + 1] = indptr[i] + n_sel
            buf_off += n_sel
        kv_idx = (
            torch.cat(indices) if indices
            else torch.empty(0, dtype=idx_dtype, device=self.device)
        )
        if h_slots:
            all_h = torch.cat(h_slots)
            all_p = torch.cat(d_pos)
            src = all_h.long().to(self.device)
            dst = self._buf_a[all_p].long()
        else:
            src = dst = None
        self._pre[layer_id] = {
            'indptr': indptr, 'idx_a': kv_idx,
            'src': src, 'dst_a': dst,
        }

    def pipeline_apply(
        self,
        layer_id: int,
        forward_metadata: Any,
        forward_batch: "ForwardBatch",
    ) -> Any:
        """Per-layer: wait for this layer's DMA event, set pre-computed metadata."""
        pre = self._pre.get(layer_id)
        if pre is None:
            return forward_metadata

        evt_idx = pre.get('_evt_idx', -1)
        if evt_idx >= 0:
            torch.cuda.current_stream().wait_event(self._layer_dma_events[evt_idx])

        forward_metadata.kv_indptr = pre['indptr']
        forward_metadata.kv_indices = pre['idx_a']
        return forward_metadata

    def end_pipeline(self) -> None:
        """Clean up pipeline state at end of decode step."""
        self._pipeline_active = False
        self._pre.clear()
        self._prefetch_launched_for = None
        self._bulk_dma_launched = False

    # ---- CUDA Graph compatibility ----------------------------------------

    def prepare_for_cuda_graph(
        self,
        all_indices: torch.Tensor,
        all_valid_lengths: torch.Tensor,
        sparse_mask: torch.Tensor,
        forward_batch: "ForwardBatch",
        layer_ids: list,
        indptr_bufs: list,
        indices_bufs: list,
        splits_bufs: list,
        full_indptr: torch.Tensor,
        full_indices: torch.Tensor,
        bs: int,
        get_num_kv_splits_fn,
    ) -> None:
        """Prepare swap-in DMA and fill CG flat buffers.

        Called from controller.prepare_cuda_graph_replay in swap-in mode.
        Runs Quest DMA, syncs, then writes metadata to the per-layer CG
        flat buffers so the captured graph reads updated data.

        Args:
            all_indices: [num_layers, actual_bs, max_sel] page indices from select_all_layers_cg
            all_valid_lengths: [num_layers, actual_bs] valid page counts
            sparse_mask: [actual_bs] which requests are sparse
            forward_batch: current batch info
            layer_ids: list of KSE layer IDs
            indptr_bufs: quest_kv_indptr_bufs — per-layer CG flat buffers
            indices_bufs: quest_kv_indices_bufs — per-layer CG flat buffers
            splits_bufs: quest_num_kv_splits_bufs — per-layer CG flat buffers
            full_indptr: dense kv_indptr [bs+1]
            full_indices: dense kv_indices
            bs: CG padded batch size
            get_num_kv_splits_fn: attn_backend.get_num_kv_splits
        """
        actual_bs = min(forward_batch.batch_size, bs)
        num_layers = len(layer_ids)
        page_size = self.config.page_size

        if actual_bs == 1 and sparse_mask[0]:
            self._prepare_cg_bs1(
                all_indices, all_valid_lengths, forward_batch,
                layer_ids, num_layers, indptr_bufs, indices_bufs,
                splits_bufs, full_indptr, full_indices, bs,
                get_num_kv_splits_fn,
            )
        else:
            self._prepare_cg_general(
                all_indices, all_valid_lengths, sparse_mask,
                forward_batch, layer_ids, num_layers, actual_bs,
                indptr_bufs, indices_bufs, splits_bufs,
                full_indptr, full_indices, bs, get_num_kv_splits_fn,
            )

    def _prepare_cg_bs1(
        self,
        all_indices, all_valid_lengths, forward_batch,
        layer_ids, num_layers, indptr_bufs, indices_bufs,
        splits_bufs, full_indptr, full_indices, bs,
        get_num_kv_splits_fn,
    ):
        """CG swap-in fast path for bs=1."""
        rpi = int(forward_batch.req_pool_indices[0].item())
        hmap = self._host_req_to_token.get(rpi)
        host_len = self._host_seq_lens.get(rpi, 0)
        seq_len = int(forward_batch.seq_lens[0].item())
        page_size = self.config.page_size

        per_layer_n_raw = all_valid_lengths[:, 0].cpu()
        max_n_raw = int(per_layer_n_raw.max().item())
        all_sel = all_indices[:, 0, :max_n_raw].long()
        all_sel_cpu = all_sel.cpu()

        offsets = torch.arange(page_size, dtype=torch.long)
        all_expanded = (
            all_sel_cpu.unsqueeze(2) * page_size
            + offsets.unsqueeze(0).unsqueeze(0)
        ).reshape(num_layers, -1)

        page_range = torch.arange(max_n_raw, dtype=torch.long)
        page_valid = page_range.unsqueeze(0) < per_layer_n_raw.unsqueeze(1)
        token_page_valid = page_valid.unsqueeze(2).expand(
            -1, -1, page_size
        ).reshape(num_layers, -1)
        token_valid = token_page_valid & (all_expanded < seq_len)

        per_layer_n_sel = token_valid.sum(dim=1).tolist()
        max_n_sel = max(per_layer_n_sel) if per_layer_n_sel else 0

        if hmap is None or host_len <= 0 or max_n_sel == 0 or max_n_sel > self._buf_a.shape[0]:
            self._fill_cg_dense(indptr_bufs, indices_bufs, splits_bufs,
                                full_indptr, full_indices, bs, num_layers,
                                get_num_kv_splits_fn)
            return

        uniform = all(n == per_layer_n_sel[0] for n in per_layer_n_sel)

        if uniform:
            n_sel = per_layer_n_sel[0]
            all_tokens = all_expanded[:, :n_sel]
            all_on_host = (all_tokens < host_len).all()

            if all_on_host:
                shared_dst = self._buf_a[:n_sel].long()
                all_h_slots = hmap[all_tokens.flatten()].reshape(num_layers, n_sel)
                all_src_gpu = all_h_slots.long().to(self.device)

                with torch.cuda.stream(self._dma_stream):
                    for i, layer_id in enumerate(layer_ids):
                        self.host_kv_manager.load_to_device_precomputed(
                            layer_id, all_src_gpu[i], shared_dst,
                            self.device_pool.get_key_buffer(layer_id),
                            self.device_pool.get_value_buffer(layer_id),
                        )
                self._dma_stream.synchronize()

                kv_idx = self._buf_a[:n_sel].long()
                indptr_val = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
                indptr_val[1] = n_sel
                for i in range(num_layers):
                    indptr_bufs[i][:bs + 1].copy_(indptr_val)
                    indices_bufs[i][:n_sel].copy_(kv_idx)
                filled = torch.tensor([n_sel], dtype=torch.int32, device=self.device)
                for i in range(num_layers):
                    get_num_kv_splits_fn(splits_bufs[i][:bs], filled[:1])
                return

        per_layer_src = []
        per_layer_dst = []
        per_layer_kv_idx = []

        for j in range(num_layers):
            n_sel_j = per_layer_n_sel[j]
            valid_j = token_valid[j]
            tokens_j = all_expanded[j][valid_j]

            hmask = tokens_j < host_len
            on_dev = ~hmask
            dst_j = self._buf_a[:n_sel_j].long()

            if on_dev.any():
                kv_idx_j = dst_j.clone()
                dp = torch.where(on_dev)[0]
                dl = tokens_j[on_dev]
                phys = self.req_to_token_pool.req_to_token[rpi, dl.long()]
                kv_idx_j[dp] = phys.to(kv_idx_j.dtype)
                per_layer_kv_idx.append(kv_idx_j)
            else:
                per_layer_kv_idx.append(dst_j)

            on_host = tokens_j[hmask]
            if on_host.numel() > 0:
                h_slots = hmap[on_host]
                host_pos = torch.where(hmask)[0]
                per_layer_src.append(h_slots.long().to(self.device))
                per_layer_dst.append(self._buf_a[host_pos].long())
            else:
                per_layer_src.append(None)
                per_layer_dst.append(None)

        with torch.cuda.stream(self._dma_stream):
            for i, layer_id in enumerate(layer_ids):
                if per_layer_src[i] is not None:
                    self.host_kv_manager.load_to_device_precomputed(
                        layer_id, per_layer_src[i], per_layer_dst[i],
                        self.device_pool.get_key_buffer(layer_id),
                        self.device_pool.get_value_buffer(layer_id),
                    )
        self._dma_stream.synchronize()

        for i in range(num_layers):
            n_sel_i = per_layer_n_sel[i]
            indptr_bufs[i][:bs + 1].zero_()
            indptr_bufs[i][1] = n_sel_i
            indices_bufs[i][:n_sel_i].copy_(per_layer_kv_idx[i])
            filled = torch.tensor([n_sel_i], dtype=torch.int32, device=self.device)
            get_num_kv_splits_fn(splits_bufs[i][:bs], filled[:1])

    def _prepare_cg_general(
        self,
        all_indices, all_valid_lengths, sparse_mask,
        forward_batch, layer_ids, num_layers, actual_bs,
        indptr_bufs, indices_bufs, splits_bufs,
        full_indptr, full_indices, bs, get_num_kv_splits_fn,
    ):
        """CG swap-in fallback for bs>1 or mixed sparse/dense."""
        results = {}
        for i, layer_id in enumerate(layer_ids):
            results[layer_id] = SelectionResult(
                granularity=Granularity.PAGE,
                selected_indices=all_indices[i, :actual_bs],
                valid_lengths=all_valid_lengths[i, :actual_bs],
                sparse_mask=sparse_mask[:actual_bs],
            )

        self._dense_kv_indptr = full_indptr[:bs + 1]
        self._dense_kv_indices = full_indices

        self.prepare_pipeline(results, forward_batch, layer_ids)
        self._dma_stream.synchronize()

        for i, layer_id in enumerate(layer_ids):
            pre = self._pre.get(layer_id)
            if pre is not None:
                n = int(pre['indptr'][-1].item())
                indptr_bufs[i][:bs + 1].zero_()
                indptr_bufs[i][:pre['indptr'].shape[0]].copy_(pre['indptr'])
                if n > 0:
                    indices_bufs[i][:n].copy_(pre['idx_a'][:n])
                pre_bs = pre['indptr'].shape[0] - 1
                filled = pre['indptr'][1:pre_bs + 1] - pre['indptr'][:pre_bs]
                splits_bufs[i][:bs].zero_()
                get_num_kv_splits_fn(splits_bufs[i][:pre_bs], filled)
            else:
                total = int(full_indptr[bs].item())
                safe = min(total, indices_bufs[i].shape[0])
                indptr_bufs[i][:bs + 1].copy_(full_indptr[:bs + 1])
                indices_bufs[i][:safe].copy_(full_indices[:safe])
                dense_lens = full_indptr[1:bs + 1] - full_indptr[:bs]
                get_num_kv_splits_fn(splits_bufs[i][:bs], dense_lens)

        self.end_pipeline()

    def _fill_cg_dense(
        self, indptr_bufs, indices_bufs, splits_bufs,
        full_indptr, full_indices, bs, num_layers,
        get_num_kv_splits_fn,
    ):
        """Fill all CG per-layer buffers with dense (full attention) indices."""
        total = int(full_indptr[bs].item())
        dense_lens = full_indptr[1:bs + 1] - full_indptr[:bs]
        for i in range(num_layers):
            indptr_bufs[i][:bs + 1].copy_(full_indptr[:bs + 1])
            safe = min(total, indices_bufs[i].shape[0])
            indices_bufs[i][:safe].copy_(full_indices[:safe])
            get_num_kv_splits_fn(splits_bufs[i][:bs], dense_lens)

    def _expand_selection(
        self,
        selected_raw: torch.Tensor,
        n_sel_raw: int,
        granularity: "Granularity",
        seq_len: int,
    ) -> tuple:
        """Expand page indices to token positions if needed. Returns (sel_cpu, n_sel)."""
        if granularity == Granularity.PAGE:
            page_size = self.config.page_size
            offsets = torch.arange(page_size, dtype=torch.long)
            token_positions = (
                selected_raw.cpu().unsqueeze(1) * page_size
                + offsets.unsqueeze(0)
            ).reshape(-1)
            token_positions = token_positions[token_positions < seq_len]
            return token_positions, token_positions.shape[0]
        else:
            return selected_raw.cpu(), n_sel_raw

    # ---- Swap-in lifecycle ------------------------------------------------

    def register_request(
        self,
        req_pool_idx: int,
        max_seq_len: int,
    ) -> None:
        """Prepare host-side tracking for a new request.

        Handles chunked prefill re-registration: if the request already has
        host slots, free them first to avoid leaking.
        """
        old_mapping = self._host_req_to_token.get(req_pool_idx)
        if old_mapping is not None:
            old_used = self._host_seq_lens.get(req_pool_idx, 0)
            if old_used > 0:
                valid_slots = old_mapping[:old_used]
                valid_slots = valid_slots[valid_slots >= 0]
                if len(valid_slots) > 0:
                    self.host_kv_manager.free(valid_slots)

        self._host_req_to_token[req_pool_idx] = torch.full(
            (max_seq_len,), -1, dtype=torch.int64
        )
        self._host_seq_lens[req_pool_idx] = 0
        logger.info(
            "SwapIn: registered req %d (max_seq=%d, %d free host slots)",
            req_pool_idx, max_seq_len, len(self.host_kv_manager._free_slots),
        )

    def unregister_request(self, req_pool_idx: int) -> None:
        """Free host resources for a completed request."""
        self._offloaded_prefill_len.pop(req_pool_idx, None)
        pending_slot = self._pending_new_token_slots.pop(req_pool_idx, None)
        if pending_slot is not None:
            self.host_kv_manager.free(torch.tensor([pending_slot], dtype=torch.int64))
        mapping = self._host_req_to_token.pop(req_pool_idx, None)
        if mapping is not None:
            used = self._host_seq_lens.pop(req_pool_idx, 0)
            if used > 0:
                valid_slots = mapping[:used]
                valid_slots = valid_slots[valid_slots >= 0]
                if len(valid_slots) > 0:
                    self.host_kv_manager.free(valid_slots)
            logger.info(
                "SwapIn: unregistered req %d (freed %d slots, %d free now)",
                req_pool_idx, used, len(self.host_kv_manager._free_slots),
            )
        else:
            logger.info(
                "SwapIn: unregister_request called for unknown req %d",
                req_pool_idx,
            )

    def offload_prefill_kv(
        self,
        req_pool_idx: int,
        seq_len: int,
    ) -> None:
        """D2H: copy all prefill KV from device → host, then free device slots."""
        device_indices = self.req_to_token_pool.req_to_token[
            req_pool_idx, :seq_len
        ].clone()

        host_slots = self.host_kv_manager.alloc(seq_len)
        if host_slots is None:
            logger.warning(
                "SwapIn: host pool full, skipping offload for req %d "
                "(will use MASK fallback)",
                req_pool_idx,
            )
            return

        for layer_id in range(self.host_kv_manager.num_layers):
            device_k = self.device_pool.get_key_buffer(layer_id)
            device_v = self.device_pool.get_value_buffer(layer_id)
            self.host_kv_manager.store_from_device(
                layer_id, host_slots, device_k, device_v, device_indices
            )

        torch.cuda.current_stream().synchronize()

        mapping = self._host_req_to_token[req_pool_idx]
        mapping[:seq_len] = host_slots
        self._host_seq_lens[req_pool_idx] = seq_len

        freed_count = 0
        can_free = (
            self.kv_pool_allocator is not None
            and self.config.start_layer == 0
        )
        if can_free:
            self.kv_pool_allocator.free(device_indices)
            freed_count = device_indices.numel()
            self._offloaded_prefill_len[req_pool_idx] = seq_len

        avail = (
            self.kv_pool_allocator.available_size()
            if self.kv_pool_allocator is not None else -1
        )
        logger.info(
            "SwapIn: offloaded %d prefill tokens for req %d to host "
            "(freed=%d device slots, pool_avail=%d)",
            seq_len, req_pool_idx, freed_count, avail,
        )

    def backup_new_token(
        self,
        req_pool_idx: int,
        out_cache_loc: torch.Tensor,
        layer_id: int,
        is_last_layer: bool,
    ) -> None:
        """Copy newly decoded token's KV from device to host for one layer.

        Called from ``after_attention()`` for each layer.  Allocates a host
        slot on the first layer, reuses it for subsequent layers, and commits
        the mapping update on the last layer.

        Args:
            req_pool_idx: Request pool index.
            out_cache_loc: [1] GPU tensor — device slot where new KV was written.
            layer_id: Current layer index.
            is_last_layer: Whether this is the last KSE layer.
        """
        if req_pool_idx not in self._pending_new_token_slots:
            host_slot = self.host_kv_manager.alloc(1)
            if host_slot is None:
                return
            self._pending_new_token_slots[req_pool_idx] = host_slot.item()

        host_slot_idx = self._pending_new_token_slots[req_pool_idx]
        host_slot = torch.tensor([host_slot_idx], dtype=torch.int64)

        device_k = self.device_pool.get_key_buffer(layer_id)
        device_v = self.device_pool.get_value_buffer(layer_id)
        self.host_kv_manager.store_from_device(
            layer_id, host_slot, device_k, device_v, out_cache_loc
        )

        if is_last_layer:
            cur_len = self._host_seq_lens[req_pool_idx]
            mapping = self._host_req_to_token[req_pool_idx]
            if cur_len >= mapping.shape[0]:
                new_mapping = torch.full(
                    (cur_len * 2,), -1, dtype=torch.int64
                )
                new_mapping[:cur_len] = mapping[:cur_len]
                self._host_req_to_token[req_pool_idx] = new_mapping
                mapping = new_mapping
            mapping[cur_len] = host_slot_idx
            self._host_seq_lens[req_pool_idx] = cur_len + 1
            del self._pending_new_token_slots[req_pool_idx]
            logger.debug(
                "SwapIn: backed up new token for req=%d host_len=%d",
                req_pool_idx, cur_len + 1,
            )
