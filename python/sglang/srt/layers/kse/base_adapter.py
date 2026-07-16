"""Abstract base class for metadata adapters."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

from sglang.srt.layers.kse.types import SelectionResult

if TYPE_CHECKING:
    from sglang.srt.layers.kse.config import KSEConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class MetadataAdapter(ABC):
    """Translates a ``SelectionResult`` into backend-specific metadata rewrites.

    Each attention backend has its own metadata format (FlashInfer uses
    ``kv_indptr`` / ``kv_indices``; FlashAttention uses ``page_table`` /
    ``cache_seqlens``; Triton uses ``kv_indptr`` / ``kv_indices``).  The
    adapter knows how to rewrite these structures to reflect the sparse
    selection.
    """

    config: "KSEConfig"

    # Capability declarations — override in subclass to enable features.
    supports_apply_all_layers: bool = False
    supports_cuda_graph: bool = False

    @abstractmethod
    def save_dense_metadata(self, forward_metadata: Any) -> None:
        """Snapshot the original (dense) metadata before any sparse rewrite.

        Metadata arrays (kv_indptr, kv_indices, etc.) are shared mutable
        buffers read by all layers. KSE rewrites them in-place via apply(),
        so the original values must be saved first. Required when KSE covers
        only a subset of layers (start_layer/end_layer) — non-KSE layers
        need the dense metadata restored afterward.
        """
        ...

    @abstractmethod
    def apply(
        self,
        result: SelectionResult,
        forward_metadata: Any,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> Any:
        """Rewrite *forward_metadata* in-place to reflect the sparse selection.

        Only rewrites entries for sparse requests (sparse_mask == True);
        dense requests' metadata is left untouched.
        """
        ...

    @abstractmethod
    def restore_dense_metadata(self, forward_metadata: Any) -> None:
        """Restore dense metadata saved by save_dense_metadata().

        Called after the last KSE layer so that subsequent non-KSE layers
        see the full (dense) metadata. When all layers are KSE layers this
        is a no-op in practice, but kept as a defensive safeguard.
        """
        ...

    # ---- CUDA graph support ------------------------------------------------

    def compute_cg_buffer_specs(
        self,
        max_bs: int,
        max_context_len: int,
        num_layers: int,
    ) -> Dict[str, int]:
        """Compute buffer sizes for CG mode.

        ``num_layers`` is the resolved KSE layer count (end_layer - start_layer).
        Callers must resolve ``end_layer == -1`` before calling.
        """
        page_size = self.config.page_size
        budget_ratio = self.config.policy_kwargs.get("token_budget_ratio", 0.3)
        num_recent = self.config.policy_kwargs.get("num_recent_pages", 4)
        max_ratio = max(budget_ratio, 1.0 if self.config.dense_layers > 0 else budget_ratio)

        max_pages = (max_context_len + page_size - 1) // page_size
        max_sparse = min(
            (int(max_ratio * max_pages) + num_recent + 1) * page_size,
            max_context_len,
        )
        per_layer_size = max(max_bs * max_sparse, 1)

        total_bytes = per_layer_size * num_layers * 8  # int64
        logger.info(
            "KSE CG buffer estimate: %d layers × %d per-layer = %.1f MB (int64 indptr+indices)",
            num_layers, per_layer_size, total_bytes / 1024 / 1024,
        )

        return {
            "num_layers": num_layers,
            "max_pages": max_pages,
            "max_sparse_tokens": max_sparse,
            "per_layer_size": per_layer_size,
            "max_bs": max_bs,
        }

    def init_cuda_graph_buffers(
        self,
        specs: Dict[str, int],
        device: torch.device,
    ) -> Dict[str, Any]:
        """Allocate CG buffers in the adapter's native format.

        Override per adapter. Returns a dict of buffer names to tensors.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support CUDA graph buffers"
        )

    def set_cuda_graph_buffers(
        self,
        layer_ids: List[int],
        **buffers: Any,
    ) -> None:
        """Receive references to CG buffers allocated by the backend."""
        pass
