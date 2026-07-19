import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_cuda

_FLASHMLA_CREATE_KV_BLOCK_SIZE = 4096
FLASHMLA_CREATE_KV_BLOCK_SIZE_TRITON = tl.constexpr(_FLASHMLA_CREATE_KV_BLOCK_SIZE)

_is_cuda = is_cuda()

if _is_cuda:
    from sgl_kernel import concat_mla_absorb_q


@triton.jit
def create_flashinfer_kv_indices_triton(
    req_to_token_ptr,  # [max_batch, max_context_len]
    req_pool_indices_ptr,
    page_kernel_lens_ptr,
    kv_indptr,
    kv_start_idx,
    kv_indices_ptr,
    req_to_token_ptr_stride: tl.constexpr,
):
    BLOCK_SIZE: tl.constexpr = 512
    pid = tl.program_id(axis=0)

    # find the req pool idx, this is for batch to token
    req_pool_index = tl.load(req_pool_indices_ptr + pid)
    kv_indices_offset = tl.load(kv_indptr + pid)

    kv_start = 0
    kv_end = 0
    if kv_start_idx:
        kv_start = tl.load(kv_start_idx + pid).to(tl.int32)
        kv_end = kv_start
    kv_end += tl.load(page_kernel_lens_ptr + pid).to(tl.int32)

    num_loop = tl.cdiv(kv_end - kv_start, BLOCK_SIZE)
    for i in range(num_loop):
        # index into req_to_token_ptr needs to be int64
        offset = tl.arange(0, BLOCK_SIZE).to(tl.int64) + i * BLOCK_SIZE
        mask = offset < kv_end - kv_start
        data = tl.load(
            req_to_token_ptr
            + req_pool_index * req_to_token_ptr_stride
            + kv_start
            + offset,
            mask=mask,
        )
        tl.store(kv_indices_ptr + kv_indices_offset + offset, data, mask=mask)


@triton.jit
def create_streaming_llm_kv_indices_triton(
    req_to_token_ptr,  # [max_batch, max_context_len]
    req_pool_indices_ptr,
    seq_lens_ptr,
    kse_lens_ptr,  # output: actual sparse len per request
    kv_indptr,
    kv_indices_ptr,
    req_to_token_ptr_stride: tl.constexpr,
    num_sink_tokens: tl.constexpr,
    window_size: tl.constexpr,
    min_seq_len: tl.constexpr,
):
    """Generate KV indices for StreamingLLM: sink tokens + sliding window.

    For each request:
      - If seq_len < min_seq_len: use all tokens (dense path)
      - Else: use first num_sink_tokens + last window_size tokens
    """
    BLOCK_SIZE: tl.constexpr = 512
    pid = tl.program_id(axis=0)

    req_pool_index = tl.load(req_pool_indices_ptr + pid)
    kv_indices_offset = tl.load(kv_indptr + pid)
    seq_len = tl.load(seq_lens_ptr + pid).to(tl.int32)

    if seq_len < min_seq_len:
        # Dense path: copy all tokens
        kse_len = seq_len
        tl.store(kse_lens_ptr + pid, kse_len)
        num_loop = tl.cdiv(seq_len, BLOCK_SIZE)
        for i in range(num_loop):
            offset = tl.arange(0, BLOCK_SIZE).to(tl.int64) + i * BLOCK_SIZE
            mask = offset < seq_len
            data = tl.load(
                req_to_token_ptr
                + req_pool_index * req_to_token_ptr_stride
                + offset,
                mask=mask,
            )
            tl.store(kv_indices_ptr + kv_indices_offset + offset, data, mask=mask)
    else:
        # Sparse path: sink + window
        actual_window = tl.minimum(window_size, seq_len - num_sink_tokens)
        kse_len = num_sink_tokens + actual_window
        tl.store(kse_lens_ptr + pid, kse_len)

        # Copy sink tokens [0, num_sink_tokens)
        num_sink_loops = tl.cdiv(num_sink_tokens, BLOCK_SIZE)
        for i in range(num_sink_loops):
            offset = tl.arange(0, BLOCK_SIZE).to(tl.int64) + i * BLOCK_SIZE
            mask = offset < num_sink_tokens
            data = tl.load(
                req_to_token_ptr
                + req_pool_index * req_to_token_ptr_stride
                + offset,
                mask=mask,
            )
            tl.store(kv_indices_ptr + kv_indices_offset + offset, data, mask=mask)

        # Copy window tokens [seq_len - actual_window, seq_len)
        window_start = seq_len - actual_window
        num_window_loops = tl.cdiv(actual_window, BLOCK_SIZE)
        for i in range(num_window_loops):
            offset = tl.arange(0, BLOCK_SIZE).to(tl.int64) + i * BLOCK_SIZE
            mask = offset < actual_window
            data = tl.load(
                req_to_token_ptr
                + req_pool_index * req_to_token_ptr_stride
                + window_start
                + offset,
                mask=mask,
            )
            tl.store(
                kv_indices_ptr + kv_indices_offset + num_sink_tokens + offset,
                data,
                mask=mask,
            )


@triton.jit
def quest_csr_fill_triton(
    selected_indices_ptr,  # [num_layers, bs, max_sel] int32 — selected page indices
    valid_lengths_ptr,     # [num_layers, bs] int32 — num selected pages per (layer, req)
    sparse_mask_ptr,       # [bs] bool — whether request uses sparse attention
    req_to_token_ptr,      # [max_batch, max_context_len] — logical→physical token map
    req_pool_indices_ptr,  # [bs] int32 — pool indices for requests
    seq_lens_ptr,          # [bs] int32 — sequence lengths
    indptr_flat_ptr,       # [num_layers, max_bs+1] int32 — output CSR indptr
    indices_flat_ptr,      # [num_layers, per_layer_size] int64 — output CSR indices
    full_indptr_ptr,       # [max_bs+1] int32 — dense fallback indptr
    full_indices_ptr,      # [total] int64 — dense fallback indices
    req_to_token_stride: tl.constexpr,
    sel_stride_0: tl.constexpr,        # num_layers stride for selected_indices
    sel_stride_1: tl.constexpr,        # bs stride for selected_indices
    vl_stride: tl.constexpr,           # num_layers stride for valid_lengths
    indptr_stride: tl.constexpr,       # num_layers stride for indptr_flat
    indices_stride: tl.constexpr,      # num_layers stride for indices_flat
    num_reqs,                          # runtime: actual number of requests
    page_size: tl.constexpr,
):
    """Fill per-layer CG buffers from page selection results.

    Grid: (num_layers,) — one program per layer.
    Each program expands selected pages to physical token indices for all requests.
    """
    PAGE_BLOCK: tl.constexpr = 64
    COPY_BLOCK: tl.constexpr = 512
    lid = tl.program_id(axis=0)

    indptr_base = lid * indptr_stride
    indices_base = lid * indices_stride
    sel_layer_base = lid * sel_stride_0
    vl_layer_base = lid * vl_stride

    tl.store(indptr_flat_ptr + indptr_base, 0)

    offset = 0
    for req_idx in range(num_reqs):
        is_sparse = tl.load(sparse_mask_ptr + req_idx)
        seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int32)

        if is_sparse:
            n_sel = tl.load(valid_lengths_ptr + vl_layer_base + req_idx).to(tl.int32)
            req_pool_idx = tl.load(req_pool_indices_ptr + req_idx)
            count = 0

            for p in range(n_sel):
                page_logical = tl.load(
                    selected_indices_ptr + sel_layer_base + req_idx * sel_stride_1 + p
                ).to(tl.int32)
                page_start = page_logical * page_size

                tok_offsets = tl.arange(0, PAGE_BLOCK).to(tl.int64)
                tok_mask = (tok_offsets < page_size) & ((page_start + tok_offsets) < seq_len)
                phys = tl.load(
                    req_to_token_ptr
                    + req_pool_idx * req_to_token_stride
                    + page_start
                    + tok_offsets,
                    mask=tok_mask,
                    other=0,
                )
                tl.store(
                    indices_flat_ptr + indices_base + offset + count + tok_offsets,
                    phys,
                    mask=tok_mask,
                )
                count += tl.sum(tok_mask.to(tl.int32))

            offset += count
        else:
            d_start = tl.load(full_indptr_ptr + req_idx).to(tl.int32)
            d_end = tl.load(full_indptr_ptr + req_idx + 1).to(tl.int32)
            count = d_end - d_start

            num_loops = tl.cdiv(count, COPY_BLOCK)
            for i in range(num_loops):
                blk_off = tl.arange(0, COPY_BLOCK).to(tl.int64) + i * COPY_BLOCK
                blk_mask = blk_off < count
                data = tl.load(
                    full_indices_ptr + d_start + blk_off,
                    mask=blk_mask,
                    other=0,
                )
                tl.store(
                    indices_flat_ptr + indices_base + offset + blk_off,
                    data,
                    mask=blk_mask,
                )
            offset += count

        tl.store(indptr_flat_ptr + indptr_base + req_idx + 1, offset)


@triton.jit
def chunkkv_fa3_fill_triton(
    selected_indices_ptr,
    valid_lengths_ptr,
    sparse_mask_ptr,
    full_page_table_ptr,
    full_cache_seqlens_ptr,
    out_page_table_ptr,
    out_seqlens_ptr,
    sel_stride_row: tl.constexpr,
    full_pt_stride_row: tl.constexpr,
    out_pt_stride_layer: tl.constexpr,
    out_pt_stride_row: tl.constexpr,
    out_sl_stride: tl.constexpr,
    num_reqs,
    pages_per_sparse: tl.constexpr,
    max_sparse_cols: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
):
    """Fill fa3 per-layer CG buffers from ChunkKV page selection.

    Grid: (num_layers,) — one program per layer.
    Clips expanded token indices to seq_len (not max_backend_cols).
    """
    lid = tl.program_id(axis=0)

    for req_idx in range(num_reqs):
        is_sparse = tl.load(sparse_mask_ptr + req_idx)

        if is_sparse:
            n_sel = tl.load(valid_lengths_ptr + req_idx).to(tl.int32)
            seq_len = tl.load(full_cache_seqlens_ptr + req_idx).to(tl.int32)

            offset = 0
            for p in range(n_sel):
                page_idx = tl.load(
                    selected_indices_ptr + req_idx * sel_stride_row + p
                ).to(tl.int32)
                page_start = page_idx * pages_per_sparse

                tok_offsets = tl.arange(0, PAGE_BLOCK)
                tok_mask = (tok_offsets < pages_per_sparse) & (
                    (page_start + tok_offsets) < seq_len
                )
                out_mask = tok_mask & ((offset + tok_offsets) < max_sparse_cols)

                phys = tl.load(
                    full_page_table_ptr
                    + req_idx * full_pt_stride_row
                    + page_start
                    + tok_offsets,
                    mask=tok_mask,
                    other=0,
                )
                tl.store(
                    out_page_table_ptr
                    + lid * out_pt_stride_layer
                    + req_idx * out_pt_stride_row
                    + offset
                    + tok_offsets,
                    phys,
                    mask=out_mask,
                )

                offset += tl.sum(tok_mask.to(tl.int32))

            tl.store(
                out_seqlens_ptr + lid * out_sl_stride + req_idx,
                offset,
            )

        else:
            cache_sl = tl.load(full_cache_seqlens_ptr + req_idx).to(tl.int32)
            n_copy = tl.minimum(cache_sl, max_sparse_cols)

            num_loops = tl.cdiv(n_copy, COPY_BLOCK)
            for i in range(num_loops):
                blk_off = tl.arange(0, COPY_BLOCK) + i * COPY_BLOCK
                blk_mask = blk_off < n_copy
                data = tl.load(
                    full_page_table_ptr
                    + req_idx * full_pt_stride_row
                    + blk_off,
                    mask=blk_mask,
                    other=0,
                )
                tl.store(
                    out_page_table_ptr
                    + lid * out_pt_stride_layer
                    + req_idx * out_pt_stride_row
                    + blk_off,
                    data,
                    mask=blk_mask,
                )

            tl.store(
                out_seqlens_ptr + lid * out_sl_stride + req_idx,
                cache_sl,
            )


@triton.jit
def quest_fa3_fill_triton(
    selected_indices_ptr,      # [num_layers, bs, max_sel] int32 — per-layer page indices
    valid_lengths_ptr,         # [num_layers, bs] int32 — num selected pages per (layer, req)
    sparse_mask_ptr,           # [bs] bool — shared across layers
    full_page_table_ptr,       # [bs, max_cols] int32 — dense page table
    full_cache_seqlens_ptr,    # [bs] int32 — dense sequence lengths
    out_page_table_ptr,        # [num_layers, bs, max_sparse_cols] int32 — output
    out_seqlens_ptr,           # [num_layers, bs] int32 — output seq lens
    sel_stride_layer: tl.constexpr,    # stride for layer dim of selected_indices
    sel_stride_row: tl.constexpr,      # stride for bs dim of selected_indices
    vl_stride: tl.constexpr,          # stride for layer dim of valid_lengths
    full_pt_stride_row: tl.constexpr,
    out_pt_stride_layer: tl.constexpr,
    out_pt_stride_row: tl.constexpr,
    out_sl_stride: tl.constexpr,
    num_reqs,
    pages_per_sparse: tl.constexpr,
    max_sparse_cols: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
):
    """Fill fa3 per-layer CG buffers from Quest per-layer page selection.

    Grid: (num_layers,) — one program per layer.
    Like chunkkv_fa3_fill_triton but with per-layer selected_indices/valid_lengths.
    """
    lid = tl.program_id(axis=0)

    for req_idx in range(num_reqs):
        is_sparse = tl.load(sparse_mask_ptr + req_idx)

        if is_sparse:
            n_sel = tl.load(
                valid_lengths_ptr + lid * vl_stride + req_idx
            ).to(tl.int32)
            seq_len = tl.load(full_cache_seqlens_ptr + req_idx).to(tl.int32)

            offset = 0
            for p in range(n_sel):
                page_idx = tl.load(
                    selected_indices_ptr
                    + lid * sel_stride_layer
                    + req_idx * sel_stride_row
                    + p
                ).to(tl.int32)
                page_start = page_idx * pages_per_sparse

                tok_offsets = tl.arange(0, PAGE_BLOCK)
                tok_mask = (tok_offsets < pages_per_sparse) & (
                    (page_start + tok_offsets) < seq_len
                )
                out_mask = tok_mask & ((offset + tok_offsets) < max_sparse_cols)

                phys = tl.load(
                    full_page_table_ptr
                    + req_idx * full_pt_stride_row
                    + page_start
                    + tok_offsets,
                    mask=tok_mask,
                    other=0,
                )
                tl.store(
                    out_page_table_ptr
                    + lid * out_pt_stride_layer
                    + req_idx * out_pt_stride_row
                    + offset
                    + tok_offsets,
                    phys,
                    mask=out_mask,
                )

                offset += tl.sum(tok_mask.to(tl.int32))

            tl.store(
                out_seqlens_ptr + lid * out_sl_stride + req_idx,
                offset,
            )

        else:
            cache_sl = tl.load(full_cache_seqlens_ptr + req_idx).to(tl.int32)
            n_copy = tl.minimum(cache_sl, max_sparse_cols)

            num_loops = tl.cdiv(n_copy, COPY_BLOCK)
            for i in range(num_loops):
                blk_off = tl.arange(0, COPY_BLOCK) + i * COPY_BLOCK
                blk_mask = blk_off < n_copy
                data = tl.load(
                    full_page_table_ptr
                    + req_idx * full_pt_stride_row
                    + blk_off,
                    mask=blk_mask,
                    other=0,
                )
                tl.store(
                    out_page_table_ptr
                    + lid * out_pt_stride_layer
                    + req_idx * out_pt_stride_row
                    + blk_off,
                    data,
                    mask=blk_mask,
                )

            tl.store(
                out_seqlens_ptr + lid * out_sl_stride + req_idx,
                cache_sl,
            )


def get_num_page_per_block_flashmla(page_size: int = 64) -> int:
    num_page_per_block = _FLASHMLA_CREATE_KV_BLOCK_SIZE // page_size
    return num_page_per_block


@triton.jit
def create_flashmla_kv_indices_triton(
    req_to_token_ptr,  # [max_batch, max_context_len]
    req_pool_indices_ptr,
    page_kernel_lens_ptr,
    kv_start_idx,
    kv_indices_ptr,
    req_to_token_ptr_stride: tl.constexpr,
    kv_indices_ptr_stride: tl.constexpr,
    PAGED_SIZE: tl.constexpr = 64,
):
    NUM_PAGE_PER_BLOCK: tl.constexpr = (
        FLASHMLA_CREATE_KV_BLOCK_SIZE_TRITON // PAGED_SIZE
    )
    pid = tl.program_id(axis=0)

    # find the req pool idx, this is for batch to token
    req_pool_index = tl.load(req_pool_indices_ptr + pid)

    kv_start = 0
    kv_end = 0
    if kv_start_idx:
        kv_start = tl.load(kv_start_idx + pid).to(tl.int32)
        kv_end = kv_start

    kv_end += tl.load(page_kernel_lens_ptr + pid).to(tl.int32)

    num_paged = tl.cdiv(kv_end - kv_start, PAGED_SIZE)
    num_pages_loop = tl.cdiv(kv_end - kv_start, FLASHMLA_CREATE_KV_BLOCK_SIZE_TRITON)

    for i in range(num_pages_loop):
        # index into req_to_token_ptr needs to be int64
        paged_offset = (
            tl.arange(0, NUM_PAGE_PER_BLOCK).to(tl.int64) + i * NUM_PAGE_PER_BLOCK
        ) * PAGED_SIZE
        paged_offset_out = tl.arange(0, NUM_PAGE_PER_BLOCK) + i * NUM_PAGE_PER_BLOCK

        mask = paged_offset < num_paged * PAGED_SIZE
        mask_out = paged_offset_out < num_paged

        data = tl.load(
            req_to_token_ptr
            + req_pool_index * req_to_token_ptr_stride
            + kv_start
            + paged_offset,
            mask=mask,
        )
        tl.store(
            kv_indices_ptr + pid * kv_indices_ptr_stride + paged_offset_out,
            data // PAGED_SIZE,
            mask=mask_out,
        )


@triton.jit
def concat_and_cast_mha_k_kernel(
    k_ptr,
    k_nope_ptr,
    k_rope_ptr,
    head_cnt: tl.constexpr,
    k_stride0: tl.constexpr,
    k_stride1: tl.constexpr,
    nope_stride0: tl.constexpr,
    nope_stride1: tl.constexpr,
    rope_stride0: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
):
    pid_loc = tl.program_id(0)
    head_range = tl.arange(0, head_cnt)

    k_head_ptr = k_ptr + pid_loc * k_stride0 + head_range[:, None] * k_stride1

    nope_offs = tl.arange(0, nope_dim)

    src_nope_ptr = (
        k_nope_ptr
        + pid_loc * nope_stride0
        + head_range[:, None] * nope_stride1
        + nope_offs[None, :]
    )
    dst_nope_ptr = k_head_ptr + nope_offs[None, :]

    src_nope = tl.load(src_nope_ptr)
    tl.store(dst_nope_ptr, src_nope)

    rope_offs = tl.arange(0, rope_dim)
    src_rope_ptr = k_rope_ptr + pid_loc * rope_stride0 + rope_offs[None, :]
    dst_rope_ptr = k_head_ptr + nope_dim + rope_offs[None, :]
    src_rope = tl.load(src_rope_ptr)
    tl.store(dst_rope_ptr, src_rope)


def concat_and_cast_mha_k_triton(
    k: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
):
    # The source data type will be implicitly converted to the target data type.
    assert (
        len(k.shape) == 3 and len(k_nope.shape) == 3 and len(k_rope.shape) == 3
    ), f"shape should be 3d, but got {k.shape=}, {k_nope.shape=}, {k_rope.shape=}"
    assert (
        k.shape[0] == k_nope.shape[0] and k.shape[0] == k_rope.shape[0]
    ), f"invalid shape, got {k.shape=}, {k_nope.shape=}, {k_rope.shape=}"
    assert (
        k.shape[1] == k_nope.shape[1] and 1 == k_rope.shape[1]
    ), f"invalid shape, got {k.shape=}, {k_nope.shape=}, {k_rope.shape=}"
    assert (
        k.shape[-1] == k_nope.shape[-1] + k_rope.shape[-1]
    ), f"invalid shape, got {k.shape=}, {k_nope.shape=}, {k_rope.shape=}"

    nope_dim = k_nope.shape[-1]
    rope_dim = k_rope.shape[-1]
    grid = (k.shape[0],)

    concat_and_cast_mha_k_kernel[grid](
        k,
        k_nope,
        k_rope,
        k.shape[1],
        k.stride(0),
        k.stride(1),
        k_nope.stride(0),
        k_nope.stride(1),
        k_rope.stride(0),
        nope_dim,
        rope_dim,
    )


@triton.jit
def pad_sequence_with_mask_kernel(
    input_ptr,  # (total_tokens, hidden)
    offsets_ptr,  # (B,)
    lengths_ptr,  # (B,)
    output_ptr,  # (B, max_len, hidden)
    mask_ptr,  # (B, max_len)
    max_len,
    hidden_dim,
    BLOCK_M: tl.constexpr,  # seq block
    BLOCK_D: tl.constexpr,  # hidden block
):
    b = tl.program_id(0)  # batch index
    m = tl.program_id(1)  # seq block index

    offset = tl.load(offsets_ptr + b)
    length = tl.load(lengths_ptr + b)

    seq_ids = m * BLOCK_M + tl.arange(0, BLOCK_M)
    hid_ids = tl.arange(0, BLOCK_D)

    seq_mask = seq_ids < max_len
    valid_token = seq_ids < length

    # input index
    in_token = offset + seq_ids
    in_ptr = input_ptr + in_token[:, None] * hidden_dim + hid_ids[None, :]

    # output index
    out_ptr = (
        output_ptr
        + b * max_len * hidden_dim
        + seq_ids[:, None] * hidden_dim
        + hid_ids[None, :]
    )

    values = tl.load(
        in_ptr,
        mask=valid_token[:, None] & (hid_ids[None, :] < hidden_dim),
        other=0.0,
    )

    tl.store(
        out_ptr,
        values,
        mask=seq_mask[:, None] & (hid_ids[None, :] < hidden_dim),
    )

    # attention mask
    if tl.program_id(2) == 0:
        mask_out_ptr = mask_ptr + b * max_len + seq_ids
        tl.store(mask_out_ptr, valid_token, mask=seq_mask)


def pad_sequence_with_mask(
    input_emb,  # (total_tokens, hidden)
    offsets,  # (B,)
    lengths,  # (B,)
    max_len,
):
    B = offsets.shape[0]
    hidden_dim = input_emb.shape[1]

    output = torch.zeros(
        (B, max_len, hidden_dim),
        device=input_emb.device,
        dtype=input_emb.dtype,
    )
    attn_mask = torch.empty(
        (B * max_len),
        device=input_emb.device,
        dtype=torch.bool,
    )

    BLOCK_D = triton.next_power_of_2(hidden_dim)
    BLOCK_M = triton.next_power_of_2(max_len)

    grid = (
        B,
        triton.cdiv(max_len, BLOCK_M),
        1,
    )

    pad_sequence_with_mask_kernel[grid](
        input_emb,
        offsets,
        lengths,
        output,
        attn_mask,
        max_len,
        hidden_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_D=BLOCK_D,
    )

    return B, output, attn_mask


@triton.jit
def seqlens_expand_kernel(
    extend_seq_lens_ptr,  # [N]
    seq_lens_ptr,  # [N]
    offsets_ptr,  # [N+1]
    output_ptr,  # [sum(extend_seq_lens)]
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid >= N:
        return

    qo_len = tl.load(extend_seq_lens_ptr + pid)
    kv_len = tl.load(seq_lens_ptr + pid)

    start = kv_len - qo_len + 1
    out_offset = tl.load(offsets_ptr + pid)

    offs = tl.arange(0, BLOCK)
    mask = offs < qo_len

    values = start + offs
    tl.store(output_ptr + out_offset + offs, values, mask=mask)


def seqlens_expand_triton(
    extend_seq_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    total_len: int,
    max_q_len: int,
):
    """
    extend_seq_lens: [N], int32, CUDA
    seq_lens:        [N], int32, CUDA
    """
    assert extend_seq_lens.is_cuda
    assert seq_lens.is_cuda

    N = extend_seq_lens.numel()

    offsets = torch.zeros(N + 1, device=extend_seq_lens.device, dtype=torch.int32)
    offsets[1:] = torch.cumsum(extend_seq_lens, dim=0)
    output = torch.empty(total_len, device=extend_seq_lens.device, dtype=torch.int32)

    BLOCK = triton.next_power_of_2(max_q_len)
    grid = (N,)

    seqlens_expand_kernel[grid](
        extend_seq_lens,
        seq_lens,
        offsets,
        output,
        N,
        BLOCK=BLOCK,
    )

    return output


# When num_kv_heads=1, we have tensors with degenerate strides,
# For example, as below, where we have stride[-3] == stride[-2]:
# - shape: [num_pages, 1, 64, 128]
# - stride: [8192, 128, 128, 1]
# This will cause TMA desc validation fail in flashinfer (trtllm-mha backend).
#
# See: https://github.com/flashinfer-ai/flashinfer/issues/2232
def canonicalize_stride(tensor: torch.Tensor) -> torch.Tensor:
    """
    Adjust degenerate strides for a tensor, make it canonical.
    """
    sizes = tensor.size()
    strides = tensor.stride()
    ndim = tensor.dim()

    need_fix = any(
        sizes[i] == 1 and strides[i] == strides[i + 1] for i in range(ndim - 1)
    )

    if not need_fix:
        return tensor

    # canonicalize the stride
    # Example:
    # - shape: [num_pages, 1, 64, 128]
    # - stride: [8192, 128, 128, 1] (wrong!)
    # Gives new stride: [8192, 8192, 128 ,1] (correct!)
    new_strides = [0] * ndim
    new_strides[-1] = 1
    for i in range(ndim - 2, -1, -1):
        new_strides[i] = new_strides[i + 1] * sizes[i + 1]

    return tensor.as_strided(sizes, new_strides)


def mla_quantize_and_rope_for_fp8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import flashinfer.rope

    """Quantize and apply RoPE for FP8 attention path.

        This function handles the FP8 quantization and RoPE application for MLA attention.
        It takes separate query/key nope and rope components, applies RoPE to the rope parts,
        quantizes all components to FP8, and merges the query components into a single tensor.

        Args:
            q_nope: Query no-position-encoding component [seq_len, num_heads, kv_lora_rank]
                - expected dtype: torch.bfloat16
            q_rope: Query RoPE component [seq_len, num_heads, qk_rope_head_dim]
                - expected dtype: torch.bfloat16
            k_nope: Key no-position-encoding component [seq_len, num_heads, kv_lora_rank]
                - expected dtype: torch.bfloat16
            k_rope: Key RoPE component [seq_len, num_heads, qk_rope_head_dim]
                - expected dtype: torch.bfloat16
            pos_ids: Position indices for each token
                - expected dtype: torch.int64 or torch.int32
            cos_sin_cache: Precomputed cosine/sine cache for RoPE
                - expected dtype: matches q_/k_ input dtype (torch.bfloat16)
            is_neox: Whether to use NeoX-style RoPE (interleaved) or GPT-style (half rotation)
            kv_lora_rank: Dimension of the no-position-encoding component
            qk_rope_head_dim: Dimension of the RoPE component

        Returns:
            tuple: (merged_q_out, k_nope_out, k_rope_out) quantized to FP8
                - merged_q_out: [seq_len, num_heads, kv_lora_rank + qk_rope_head_dim], dtype=torch.float8_e4m3fn
                - k_nope_out:   [seq_len, num_heads, kv_lora_rank], dtype=torch.float8_e4m3fn
                - k_rope_out:   [seq_len, num_heads, qk_rope_head_dim], dtype=torch.float8_e4m3fn
        """
    attn_dtype = torch.float8_e4m3fn
    q_len, num_heads = q_rope.shape[0], q_rope.shape[1]

    # Allocate output tensors with FP8 dtype
    # Query output will contain merged nope + rope components
    q_out = q_rope.new_empty(
        q_len,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        dtype=attn_dtype,
    )

    # Key outputs maintain original shapes but with FP8 dtype
    k_rope_out = k_rope.new_empty(k_rope.shape, dtype=attn_dtype)
    k_nope_out = k_nope.new_empty(k_nope.shape, dtype=attn_dtype)

    # Apply RoPE and quantize all components in a single fused kernel call
    # This kernel handles:
    # 1. RoPE application to q_rope and k_rope using cos_sin_cache and positions
    # 2. Quantization of all components to FP8 format
    # 3. Output placement into pre-allocated tensors
    flashinfer.rope.mla_rope_quantize_fp8(
        q_rope=q_rope,
        k_rope=k_rope,
        q_nope=q_nope,
        k_nope=k_nope,
        cos_sin_cache=cos_sin_cache,
        pos_ids=pos_ids,
        is_neox=is_neox,
        quantize_dtype=attn_dtype,
        # Output tensor slicing: q_out contains [nope_part, rope_part]
        q_rope_out=q_out[..., kv_lora_rank:],  # RoPE part goes to end
        k_rope_out=k_rope_out,
        q_nope_out=q_out[..., :kv_lora_rank],  # Nope part goes to beginning
        k_nope_out=k_nope_out,
        # Quantization scales (set to 1.0 for no additional scaling)
        quant_scale_q=1.0,
        quant_scale_kv=1.0,
    )

    return q_out, k_nope_out, k_rope_out


def concat_mla_absorb_q_general(q_nope, q_rope):
    if _is_cuda and q_nope.shape[-1] == 512 and q_rope.shape[-1] == 64:
        return concat_mla_absorb_q(q_nope, q_rope)
    else:
        return torch.cat([q_nope, q_rope], dim=-1)
