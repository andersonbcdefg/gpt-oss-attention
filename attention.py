"""FlashAttention w/support for learned sinks and banded attention.

This is an expanded version of the Flash Attention v2 implementation (see https://tridao.me/publications/flash2/flash2.pdf)
which can be found at https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html.

This version has been extended to support banded attention and learned attention sinks.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    Sinks,
    sm_scale,
    M,
    Out,
    Start_q,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,  #
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,  #
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,  #
    stride_oz,
    stride_oh,
    stride_om,
    stride_ok,  #
    Z,
    H,
    N_Q_CTX,  # query length (padded to BLOCK_M)
    N_Q_VALID,  # true Q length (unpadded)
    N_KV_CTX,  # true KV length (unpadded)
    N_KV_CTX_PAD,  # padded KV length (multiple of BLOCK_N)
    HEAD_DIM: tl.constexpr,  #
    BLOCK_M: tl.constexpr,  #
    BLOCK_N: tl.constexpr,  #
    BANDWIDTH: tl.constexpr,
):
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_q = tl.load(Start_q).to(tl.int32)

    # program ids
    start_m = tl.program_id(0)  # which block of queries
    off_hz = tl.program_id(1)  # which (batch, head)
    off_z = off_hz // H
    off_h = off_hz % H

    # base offsets
    q_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
    k_offset = off_z.to(tl.int64) * stride_kz + off_h.to(tl.int64) * stride_kh
    v_offset = off_z.to(tl.int64) * stride_vz + off_h.to(tl.int64) * stride_vh
    o_offset = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

    # block pointers (note: K/V use PADDED shapes)
    Q_block_ptr = tl.make_block_ptr(
        base=Q + q_offset,
        shape=(N_Q_CTX, HEAD_DIM),
        strides=(stride_qm, stride_qk),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + v_offset,
        shape=(N_KV_CTX_PAD, HEAD_DIM),  # PADDED
        strides=(stride_vn, stride_vk),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K + k_offset,
        shape=(HEAD_DIM, N_KV_CTX_PAD),  # PADDED
        strides=(stride_kk, stride_kn),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    O_block_ptr = tl.make_block_ptr(
        base=Out + o_offset,
        shape=(N_Q_CTX, HEAD_DIM),
        strides=(stride_om, stride_ok),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )

    # sinks (per head)
    sink = tl.load(Sinks + off_h).to(tl.float32) if Sinks is not None else 0.0

    # per-thread offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # accumulators
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + sink  # running max (without sink)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)  # running lSE numerator (without sink)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale
    q = tl.load(Q_block_ptr)

    # compute causal window [lo, hi)
    if BANDWIDTH:
        lo = tl.maximum(0, start_q + start_m * BLOCK_M - BANDWIDTH)
    else:
        # No sliding window: allow from key index 0 up to causal hi
        lo = 0

    # latest allowed key index is just past the last causal key for this block
    hi = start_q + start_m * BLOCK_M + BLOCK_M

    # clamp to padded KV bounds
    lo = tl.maximum(lo, 0)
    hi = tl.minimum(hi, N_KV_CTX_PAD)

    # nothing to attend -> still perform tail math to match original semantics
    if lo >= hi:
        sink_term = tl.math.exp(sink - m_i)
        z = l_i + sink_term
        acc = acc / z[:, None]
        m_i = m_i + tl.math.log(l_i)  # log(0) -> -inf when no keys
        tl.store(M + off_hz * N_Q_CTX + offs_m, m_i, mask=offs_m < N_Q_VALID)
        tl.store(O_block_ptr, acc.to(Out.type.element_ty))
        return

    # align lo down to BLOCK_N for safe tile loads
    orig_lo = lo
    lo = (lo // BLOCK_N) * BLOCK_N

    # advance K/V pointers to aligned lo
    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    # main KV loop
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)  # now truthful

        # base causal future mask
        mask = (start_n + offs_n)[None, :] > (start_q + offs_m)[:, None]
        # pre-mask keys before the original (unaligned) lo in the first tile
        pre = (start_n + offs_n)[None, :] < orig_lo
        mask = mask | pre
        # bandwidth mask (too old)
        if BANDWIDTH:
            too_old = (start_n + offs_n[None, :]) < (
                start_q + offs_m[:, None] - BANDWIDTH + 1
            )
            mask = mask | too_old
        # pad mask: exclude keys from padded tail beyond true N_KV_CTX
        pad = (start_n + offs_n)[None, :] >= N_KV_CTX
        mask = mask | pad

        k = tl.load(K_block_ptr)
        qk = tl.dot(q, k, allow_tf32=False)
        qk = qk * qk_scale + tl.where(mask, -1.0e6, 0.0)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.math.exp(qk)
        alpha = tl.math.exp(m_i - m_ij)
        l_ij = tl.sum(p, 1)

        acc = acc * alpha[:, None]
        v = tl.load(V_block_ptr).to(tl.float32)
        acc = tl.dot(p, v, acc, allow_tf32=False)

        l_i = l_i * alpha + l_ij
        m_i = m_ij

        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

    # finalize with sink normalization (sink excluded from M by design)
    sink_term = tl.math.exp(sink - m_i)
    z = l_i + sink_term
    acc = acc / z[:, None]
    m_i = m_i + tl.math.log(l_i)

    tl.store(M + off_hz * N_Q_CTX + offs_m, m_i, mask=offs_m < N_Q_VALID)
    tl.store(O_block_ptr, acc.to(Out.type.element_ty))


@triton.jit
def _attn_bwd(
    Q,
    K,
    V,
    Sinks,
    sm_scale,
    M,
    DO,  # grad wrt Out
    dQ,
    dK,
    dV,
    dSinks,
    Start_q,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,  #
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,  #
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,  #
    stride_oz,
    stride_oh,
    stride_om,
    stride_ok,  #
    Z,
    H,
    N_Q_CTX_PAD,
    N_Q_VALID,
    N_KV_CTX,  # true KV length (unpadded)
    N_KV_CTX_PAD,  # padded KV length (multiple of BLOCK_N)
    HEAD_DIM: tl.constexpr,  #
    BLOCK_M: tl.constexpr,  #
    BLOCK_N: tl.constexpr,  #
    BANDWIDTH: tl.constexpr,
):
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_q = tl.load(Start_q).to(tl.int32)

    # which query block / (batch,head)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    # base offsets
    q_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
    k_offset = off_z.to(tl.int64) * stride_kz + off_h.to(tl.int64) * stride_kh
    v_offset = off_z.to(tl.int64) * stride_vz + off_h.to(tl.int64) * stride_vh
    o_offset = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

    # block pointers
    Q_block_ptr = tl.make_block_ptr(
        base=Q + q_offset,
        shape=(N_Q_CTX_PAD, HEAD_DIM),
        strides=(stride_qm, stride_qk),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    DO_block_ptr = tl.make_block_ptr(
        base=DO + o_offset,
        shape=(N_Q_CTX_PAD, HEAD_DIM),
        strides=(stride_om, stride_ok),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    # K/V use PADDED KV shapes
    V_block_ptr = tl.make_block_ptr(
        base=V + v_offset,
        shape=(N_KV_CTX_PAD, HEAD_DIM),
        strides=(stride_vn, stride_vk),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    Vt_block_ptr = tl.make_block_ptr(
        base=V + v_offset,
        shape=(HEAD_DIM, N_KV_CTX_PAD),
        strides=(stride_vk, stride_vn),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K + k_offset,
        shape=(HEAD_DIM, N_KV_CTX_PAD),
        strides=(stride_kk, stride_kn),
        offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N),
        order=(0, 1),
    )

    # sinks & per-row logsumexp (without sink)
    sink = tl.load(Sinks + off_h).to(tl.float32) if Sinks is not None else 0.0

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    M_rows = tl.load(M + off_hz * N_Q_CTX_PAD + offs_m, mask=offs_m < N_Q_VALID, other=0.0).to(tl.float32)
    # denom_log = logaddexp(M_rows, sink)
    max_ms = tl.maximum(M_rows, sink)
    denom_log = max_ms + tl.math.log(
        tl.math.exp(M_rows - max_ms) + tl.math.exp(sink - max_ms)
    )

    q = tl.load(Q_block_ptr).to(tl.float32)
    do = tl.load(DO_block_ptr).to(tl.float32)

    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    row_sum_acc = tl.zeros([BLOCK_M], dtype=tl.float32)

    # --- causal window [lo, hi) ---
    if BANDWIDTH:
        lo = tl.maximum(0, start_q + start_m * BLOCK_M - BANDWIDTH)
    else:
        # No sliding window: allow from key index 0 up to causal hi
        lo = 0
    hi = start_q + start_m * BLOCK_M + BLOCK_M
    lo = tl.maximum(lo, 0)
    hi = tl.minimum(hi, N_KV_CTX_PAD)

    if lo >= hi:
        # nothing to attend; write zeros for this block and return
        dQ_block_ptr = tl.make_block_ptr(
            base=dQ + q_offset,
            shape=(N_Q_CTX_PAD, HEAD_DIM),
            strides=(stride_qm, stride_qk),
            offsets=(start_m * BLOCK_M, 0),
            block_shape=(BLOCK_M, HEAD_DIM),
            order=(1, 0),
        )
        tl.store(dQ_block_ptr, tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32))
        return

    orig_lo = lo
    lo = (lo // BLOCK_N) * BLOCK_N

    # advance K/V/Vt to aligned lo
    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))
    Vt_block_ptr = tl.advance(Vt_block_ptr, (0, lo))

    # Pass 1: accumulate full per-row sum_j p_ij * dp_ij across all tiles
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)

        future = (start_n + offs_n)[None, :] > (start_q + offs_m)[:, None]
        pre = (start_n + offs_n)[None, :] < orig_lo
        too_old = (
            (start_n + offs_n[None, :]) < (start_q + offs_m[:, None] - BANDWIDTH + 1)
            if BANDWIDTH
            else False
        )
        pad = (start_n + offs_n)[None, :] >= N_KV_CTX
        mask = future | pre | too_old | pad

        k = tl.load(K_block_ptr)
        vt = tl.load(Vt_block_ptr).to(tl.float32)

        qk = tl.dot(q, k, allow_tf32=False) * sm_scale + tl.where(mask, -1.0e6, 0.0)
        p = tl.math.exp(qk - denom_log[:, None])
        dp = tl.dot(do, vt, allow_tf32=False)
        row_sum_acc += tl.sum(p * dp, 1)

        Vt_block_ptr = tl.advance(Vt_block_ptr, (0, BLOCK_N))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

    # Reset pointers back to aligned lo for pass 2
    span = hi - lo
    n_tiles = (span + BLOCK_N - 1) // BLOCK_N
    reset_cols = n_tiles * BLOCK_N
    K_block_ptr = tl.advance(K_block_ptr, (0, -reset_cols))
    V_block_ptr = tl.advance(V_block_ptr, (-reset_cols, 0))
    Vt_block_ptr = tl.advance(Vt_block_ptr, (0, -reset_cols))

    # Pass 2: compute grads using full-row rowsum
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)

        future = (start_n + offs_n)[None, :] > (start_q + offs_m)[:, None]
        pre = (start_n + offs_n)[None, :] < orig_lo
        too_old = (
            (start_n + offs_n[None, :]) < (start_q + offs_m[:, None] - BANDWIDTH + 1)
            if BANDWIDTH
            else False
        )
        pad = (start_n + offs_n)[None, :] >= N_KV_CTX
        mask = future | pre | too_old | pad

        k = tl.load(K_block_ptr)
        v = tl.load(V_block_ptr).to(tl.float32)
        vt = tl.load(Vt_block_ptr).to(tl.float32)

        qk = tl.dot(q, k, allow_tf32=False) * sm_scale + tl.where(mask, -1.0e6, 0.0)
        p = tl.math.exp(qk - denom_log[:, None])
        dp = tl.dot(do, vt, allow_tf32=False)
        dS = p * (dp - row_sum_acc[:, None])

        # dV += p^T @ do
        dv_part = tl.dot(p.T, do, allow_tf32=False, out_dtype=tl.float32)

        # dQ accumulation
        dq_acc = dq_acc + tl.dot(dS, k.T, allow_tf32=False) * sm_scale

        # dK += q^T @ dS
        dk_part = tl.dot(q.T, dS, allow_tf32=False, out_dtype=tl.float32) * sm_scale

        # Guard atomics to true KV range
        kv_idx = start_n + offs_n
        valid_n = kv_idx < N_KV_CTX

        dv_part = tl.where(valid_n[:, None], dv_part, 0.0)
        dk_part = tl.where(valid_n[None, :], dk_part, 0.0)

        dV_base = (
            dV
            + v_offset
            + kv_idx[:, None] * stride_vn
            + tl.arange(0, HEAD_DIM)[None, :] * stride_vk
        )
        tl.atomic_add(dV_base, dv_part)

        dK_base = (
            dK
            + k_offset
            + tl.arange(0, HEAD_DIM)[:, None] * stride_kk
            + kv_idx[None, :] * stride_kn
        )
        tl.atomic_add(dK_base, dk_part)

        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        Vt_block_ptr = tl.advance(Vt_block_ptr, (0, BLOCK_N))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

    # write dQ for valid rows; zeros for padded query rows
    valid_m = offs_m < N_Q_VALID
    dQ_block_ptr = tl.make_block_ptr(
        base=dQ + q_offset,
        shape=(N_Q_CTX_PAD, HEAD_DIM),
        strides=(stride_qm, stride_qk),
        offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    out_dq = dq_acc * valid_m[:, None].to(tl.float32)
    tl.store(dQ_block_ptr, out_dq)

    # dSinks accumulation: -P_sink * sum_row(p * dp)
    ps = tl.math.exp(sink - denom_log)  # [BLOCK_M]
    ds = -ps * row_sum_acc
    tl.atomic_add(dSinks + off_h, tl.sum(ds, axis=0))


class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sinks, sm_scale, bandwidth, start_q):
        """
        q: [bs, n_ctx, n_kv_heads, repeat_kv, d]
        k: [bs, n_kv_ctx, n_kv_heads, d]
        v: [bs, n_kv_ctx, n_kv_heads, d]
        sinks: [n_kv_heads * repeat_kv] or None
        start_q: tensor([int32]) with length 1
        """
        assert len(start_q) == 1
        bs, n_ctx, n_kv_heads, repeat_kv, HEAD_DIM_Q = q.shape
        bs2, n_kv_ctx, n_kv_heads2, HEAD_DIM_K = k.shape
        bs3, n_kv_ctx2, n_kv_heads3, HEAD_DIM_V = v.shape
        assert bs == bs2 == bs3
        assert n_kv_heads == n_kv_heads2 == n_kv_heads3
        assert n_kv_ctx == n_kv_ctx2
        assert HEAD_DIM_Q == HEAD_DIM_K == HEAD_DIM_V
        assert HEAD_DIM_K in {16, 32, 64, 128, 256}

        n_heads = n_kv_heads * repeat_kv

        # collapse repeat_kv into the head axis and move seq to -2
        q = (
            q.view(bs, n_ctx, n_heads, HEAD_DIM_Q).transpose(1, 2).contiguous()
        )  # [bs, H, M, d]
        k = (
            k.repeat_interleave(repeat_kv, dim=2).transpose(1, 2).contiguous()
        )  # [bs, H, N, d]
        v = (
            v.repeat_interleave(repeat_kv, dim=2).transpose(1, 2).contiguous()
        )  # [bs, H, N, d]

        BLOCK_M = 64
        BLOCK_N = 64

        # pad to block multiples (query length M, key length N)
        m_pad = (BLOCK_M - (n_ctx % BLOCK_M)) % BLOCK_M
        n_pad = (BLOCK_N - (n_kv_ctx % BLOCK_N)) % BLOCK_N

        if m_pad:
            q = torch.nn.functional.pad(q, (0, 0, 0, m_pad))  # pad rows in M dim
        if n_pad:
            k = torch.nn.functional.pad(k, (0, 0, 0, n_pad))  # pad rows in N dim
            v = torch.nn.functional.pad(v, (0, 0, 0, n_pad))

        N_Q_CTX_PAD = n_ctx + m_pad
        N_KV_CTX_PAD = n_kv_ctx + n_pad

        # outputs & scratch
        o = torch.empty_like(q)  # [bs, H, N_Q_CTX_PAD, d]
        # M stores per-row logsumexp (without sink) for bwd; size matches padded M
        M = torch.empty(
            (bs, n_heads, N_Q_CTX_PAD), device=q.device, dtype=torch.float32
        )

        # launch grid
        grid = (triton.cdiv(n_ctx, BLOCK_M), bs * n_heads, 1)

        _attn_fwd[grid](
            q,
            k,
            v,
            sinks,
            sm_scale,
            M,
            o,  # tensors
            start_q,  # causal offset
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),  # q strides
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),  # k strides
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),  # v strides
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),  # o strides
            q.shape[0],  # Z (batch)
            q.shape[1],  # H (heads)
            N_Q_CTX=N_Q_CTX_PAD,
            N_Q_VALID=n_ctx,  # true (unpadded) Q length for masking
            N_KV_CTX=n_kv_ctx,  # true (unpadded) KV length for masking
            N_KV_CTX_PAD=N_KV_CTX_PAD,  # padded KV length for safe loads
            HEAD_DIM=HEAD_DIM_K,
            BANDWIDTH=bandwidth,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

        # save for backward
        ctx.save_for_backward(q, k, v, sinks, o, M, start_q)
        ctx.sm_scale = sm_scale
        ctx.bandwidth = bandwidth
        ctx.n_ctx = n_ctx
        ctx.n_kv_ctx = n_kv_ctx
        ctx.n_kv_ctx_pad = N_KV_CTX_PAD
        ctx.repeat_kv = repeat_kv
        ctx.n_heads = n_heads
        ctx.head_dim = HEAD_DIM_K

        # slice away padded rows and restore API shape [bs, n_ctx, n_heads*head_dim]
        o = o[:, :, :n_ctx, :].transpose(1, 2).contiguous()
        o = o.view(bs, n_ctx, n_heads * HEAD_DIM_V)
        return o

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, sinks, o, M, start_q = ctx.saved_tensors
        sm_scale = ctx.sm_scale
        bandwidth = ctx.bandwidth
        n_ctx = ctx.n_ctx
        n_kv_ctx = ctx.n_kv_ctx
        repeat_kv = ctx.repeat_kv
        n_heads = ctx.n_heads
        head_dim = ctx.head_dim

        bs = q.shape[0]
        N_Q_CTX_PAD = q.shape[2]

        # Prepare DO padded to N_Q_CTX_PAD
        do = grad_out.view(bs, n_ctx, n_heads, head_dim).transpose(1, 2).contiguous()
        do_pad = torch.zeros(
            (bs, n_heads, N_Q_CTX_PAD, head_dim), device=do.device, dtype=do.dtype
        )
        do_pad[:, :, :n_ctx, :] = do

        # Allocate grads buffers matching q/k/v layouts (float32 accum)
        dQ_buf = torch.zeros_like(q, dtype=torch.float32)
        dK_buf = torch.zeros_like(k, dtype=torch.float32)
        dV_buf = torch.zeros_like(v, dtype=torch.float32)
        dSinks_buf = torch.zeros((n_heads,), device=q.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(n_ctx, BLOCK_M), bs * n_heads, 1)
        n_kv_ctx_pad = ctx.n_kv_ctx_pad
        _attn_bwd[grid](
            q,
            k,
            v,
            sinks,
            sm_scale,
            M,
            do_pad,
            dQ_buf,
            dK_buf,
            dV_buf,
            dSinks_buf,
            start_q,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            do_pad.stride(0),
            do_pad.stride(1),
            do_pad.stride(2),
            do_pad.stride(3),
            q.shape[0],
            q.shape[1],
            N_Q_CTX_PAD=N_Q_CTX_PAD,
            N_Q_VALID=n_ctx,
            N_KV_CTX=n_kv_ctx,
            N_KV_CTX_PAD=n_kv_ctx_pad,  # <-- new
            HEAD_DIM=head_dim,
            BANDWIDTH=bandwidth,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

        # Slice to valid rows and reshape/collapse to original API shapes
        dQ = dQ_buf[:, :, :n_ctx, :].to(q.dtype).transpose(1, 2).contiguous()
        dQ = dQ.view(bs, n_ctx, n_heads // repeat_kv, repeat_kv, head_dim)

        def collapse_repeat(t):
            t = t[:, :, :n_kv_ctx, :].to(torch.float32)
            t = t.view(bs, n_heads // repeat_kv, repeat_kv, n_kv_ctx, head_dim)
            t = t.sum(dim=2)
            t = t.transpose(1, 2).contiguous()  # [bs, n_kv_ctx, n_kv_heads, head_dim]
            return t.to(k.dtype)

        dK_out = collapse_repeat(dK_buf)
        dV_out = collapse_repeat(dV_buf)
        d_sinks = dSinks_buf.to(sinks.dtype)

        return dQ, dK_out, dV_out, d_sinks, None, None, None


attention = _attention.apply


def attention_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float = 0.125,
    sliding_window: int | None = None,
    start_q: torch.LongTensor = 0,
):
    batch_size, num_queries, num_key_value_heads, num_key_value_groups, head_dim = (
        query.shape
    )
    batch_size, num_keys, num_key_value_heads, head_dim = key.shape

    sinks = sinks.view(1, num_key_value_heads, num_key_value_groups, 1, 1).float()
    key = key.unsqueeze(3)
    value = value.unsqueeze(3)

    pos_keys = torch.arange(num_keys, device=query.device)
    pos_queries = torch.arange(num_queries, device=query.device) + start_q
    mask = pos_keys[None, :] > pos_queries[:, None]
    mask = mask.float().masked_fill(mask, float("-inf"))

    if sliding_window:
        too_old = pos_keys[None, :] < (pos_queries[:, None] - sliding_window + 1)
        mask.masked_fill_(too_old, float("-inf"))

    logits = torch.einsum("bqhmd,bkhmd->bhmqk", query.float(), key.float()) * sm_scale
    logits = logits + mask[None, None, None, :, :]

    logits_max = torch.max(logits, dim=-1, keepdim=True).values
    logits_or_sinks_max = torch.maximum(sinks, logits_max)
    sinks = torch.exp(sinks - logits_or_sinks_max)
    unnormalized_scores = torch.exp(logits - logits_or_sinks_max)
    normalizer = unnormalized_scores.sum(dim=-1, keepdim=True) + sinks
    scores = unnormalized_scores / normalizer

    output = torch.einsum("bhmqk,bkhmd->bqhmd", scores, value.float())

    output = output.reshape(
        batch_size, num_queries, num_key_value_heads * num_key_value_groups * head_dim
    ).bfloat16()
    return output
