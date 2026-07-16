"""CPU-side KV storage for KSE swap-in mode.

Uses ``sgl_kernel.kvcacheio.transfer_kv_per_layer`` for batched DMA
when available, falling back to plain PyTorch gather+copy.
"""

from __future__ import annotations

import logging
from typing import List

import torch

try:
    from sgl_kernel.kvcacheio import transfer_kv_per_layer

    _HAS_KVCACHEIO = True
except ImportError:
    _HAS_KVCACHEIO = False

logger = logging.getLogger(__name__)


class HostKVManager:
    """Pinned-memory KV storage with per-slot alloc/free."""

    def __init__(
        self,
        max_tokens: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ):
        self.max_tokens = max_tokens
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype

        self.k_buffer = torch.zeros(
            num_layers,
            max_tokens,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            pin_memory=True,
        )
        self.v_buffer = torch.zeros(
            num_layers,
            max_tokens,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            pin_memory=True,
        )

        self._free_slots: List[int] = list(range(max_tokens - 1, -1, -1))

        self._item_size = num_kv_heads * head_dim * dtype.itemsize
        self._use_kernel = _HAS_KVCACHEIO

        logger.info(
            "HostKVManager: %d tokens, %d layers, %d heads, dim=%d, dtype=%s, "
            "pinned=%.1f MB, dma=%s",
            max_tokens,
            num_layers,
            num_kv_heads,
            head_dim,
            dtype,
            2 * max_tokens * num_layers * num_kv_heads * head_dim
            * dtype.itemsize
            / 1e6,
            "sgl_kernel" if self._use_kernel else "pytorch",
        )

    def alloc(self, n: int) -> torch.Tensor:
        """Allocate *n* host slots.  Returns a 1-D int64 CPU tensor, or None if full."""
        if len(self._free_slots) < n:
            logger.warning(
                "HostKVManager: cannot allocate %d slots (%d free), "
                "falling back to MASK",
                n, len(self._free_slots),
            )
            return None
        slots = self._free_slots[-n:]
        del self._free_slots[-n:]
        return torch.tensor(slots, dtype=torch.int64)

    def free(self, slots: torch.Tensor) -> None:
        """Return slots to the free pool."""
        self._free_slots.extend(slots.tolist())

    def store_from_device(
        self,
        layer_id: int,
        host_slots: torch.Tensor,
        device_k: torch.Tensor,
        device_v: torch.Tensor,
        device_indices: torch.Tensor,
    ) -> None:
        """Copy KV from device buffer slots to host slots for one layer."""
        if self._use_kernel:
            src_idx = device_indices.long().cuda()
            dst_idx = host_slots.long().cuda()
            transfer_kv_per_layer(
                src_k=device_k,
                dst_k=self.k_buffer[layer_id],
                src_v=device_v,
                dst_v=self.v_buffer[layer_id],
                src_indices=src_idx,
                dst_indices=dst_idx,
                item_size=self._item_size,
            )
        else:
            gathered_k = device_k[device_indices.long()].cpu()
            gathered_v = device_v[device_indices.long()].cpu()
            self.k_buffer[layer_id, host_slots.long()] = gathered_k
            self.v_buffer[layer_id, host_slots.long()] = gathered_v

    def load_to_device(
        self,
        layer_id: int,
        host_slots: torch.Tensor,
        device_k: torch.Tensor,
        device_v: torch.Tensor,
        device_indices: torch.Tensor,
    ) -> None:
        """Copy KV from host slots to device buffer slots for one layer."""
        if self._use_kernel:
            src_idx = host_slots.long().cuda()
            dst_idx = device_indices.long().cuda()
            transfer_kv_per_layer(
                src_k=self.k_buffer[layer_id],
                dst_k=device_k,
                src_v=self.v_buffer[layer_id],
                dst_v=device_v,
                src_indices=src_idx,
                dst_indices=dst_idx,
                item_size=self._item_size,
            )
        else:
            host_k = self.k_buffer[layer_id, host_slots.long()]
            host_v = self.v_buffer[layer_id, host_slots.long()]
            device_k[device_indices.long()] = host_k.to(
                device_k.device, non_blocking=True
            )
            device_v[device_indices.long()] = host_v.to(
                device_v.device, non_blocking=True
            )

    def load_to_device_precomputed(
        self,
        layer_id: int,
        src_idx_gpu: torch.Tensor,
        dst_idx_gpu: torch.Tensor,
        device_k: torch.Tensor,
        device_v: torch.Tensor,
    ) -> None:
        """Copy KV with pre-computed GPU index tensors (avoids per-call CPU->GPU copy)."""
        if self._use_kernel:
            transfer_kv_per_layer(
                src_k=self.k_buffer[layer_id],
                dst_k=device_k,
                src_v=self.v_buffer[layer_id],
                dst_v=device_v,
                src_indices=src_idx_gpu,
                dst_indices=dst_idx_gpu,
                item_size=self._item_size,
            )
        else:
            host_idx = src_idx_gpu.cpu()
            host_k = self.k_buffer[layer_id, host_idx]
            host_v = self.v_buffer[layer_id, host_idx]
            device_k[dst_idx_gpu] = host_k.to(
                device_k.device, non_blocking=True
            )
            device_v[dst_idx_gpu] = host_v.to(
                device_v.device, non_blocking=True
            )
