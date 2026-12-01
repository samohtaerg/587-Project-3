"""FlashAttention-2: a tiled PyTorch reference, a Triton forward kernel, and backward passes.

Shapes used throughout (one head, the head dimension is folded into the batch dimension):
    Q: (B, N_q, d)    K, V: (B, N_k, d)    O: (B, N_q, d)    L: (B, N_q)
where L_i = log sum_j exp(S_ij) is the row-wise logsumexp of the scaled scores S = Q K^T / sqrt(d).

Classes exported
----------------
FlashAttentionPytorch       tiled forward in pure PyTorch (Algorithm 1), backward = compiled PyTorch (Eqs. 13-19)
FlashAttentionTriton        Triton forward kernel,                     backward = compiled PyTorch (Eqs. 13-19)
FlashAttentionTritonFull    Triton forward kernel,                     backward = two Triton kernels (dK/dV and dQ)
"""

from __future__ import annotations

import math
import os

import torch

try:  # Triton is only needed for the Triton classes.
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

MASK_VALUE = -1e6  # added to masked-out scores, as the handout specifies


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# ---------------------------------------------------------------------------------------------
# Backward pass in PyTorch (Eqs. 13-19), compiled with torch.compile
# ---------------------------------------------------------------------------------------------
def _flash_backward_eager(Q, K, V, O, dO, L, is_causal: bool):
    """Recomputation backward. All arithmetic in fp32, results cast back to the input dtype."""
    in_dtype = Q.dtype
    Qf, Kf, Vf, Of, dOf = (t.float() for t in (Q, K, V, O, dO))
    scale = 1.0 / math.sqrt(Q.shape[-1])

    D = (Of * dOf).sum(dim=-1)  # (B, N_q)  D_i = rowsum(O ∘ dO)
    S = torch.matmul(Qf, Kf.transpose(-1, -2)) * scale  # (13)
    if is_causal:
        n_q, n_k = S.shape[-2], S.shape[-1]
        q_idx = torch.arange(n_q, device=S.device)[:, None]
        k_idx = torch.arange(n_k, device=S.device)[None, :]
        S = S + torch.where(q_idx >= k_idx, 0.0, MASK_VALUE)
    P = torch.exp(S - L.float()[..., None])  # (14)
    dV = torch.matmul(P.transpose(-1, -2), dOf)  # (15)
    dP = torch.matmul(dOf, Vf.transpose(-1, -2))  # (16)
    dS = P * (dP - D[..., None])  # (17)
    dQ = torch.matmul(dS, Kf) * scale  # (18)
    dK = torch.matmul(dS.transpose(-1, -2), Qf) * scale  # (19)
    return dQ.to(in_dtype), dK.to(in_dtype), dV.to(in_dtype)


_compiled_backward = None
_compile_failed = False


def flash_backward(Q, K, V, O, dO, L, is_causal: bool):
    """torch.compile'd version of the recomputation backward, falling back to eager if the
    compiler toolchain is unavailable on this machine."""
    global _compiled_backward, _compile_failed
    if os.environ.get("FLASH_NO_COMPILE", "0") == "1" or _compile_failed:
        return _flash_backward_eager(Q, K, V, O, dO, L, is_causal)
    if _compiled_backward is None:
        _compiled_backward = torch.compile(_flash_backward_eager, dynamic=False)
    try:
        return _compiled_backward(Q, K, V, O, dO, L, is_causal)
    except Exception as err:  # pragma: no cover - toolchain problems
        print(f"[flash_attention] torch.compile failed ({type(err).__name__}); using eager backward.")
        _compile_failed = True
        return _flash_backward_eager(Q, K, V, O, dO, L, is_causal)


# ---------------------------------------------------------------------------------------------
# (a) Tiled forward in pure PyTorch (Algorithm 1)
# ---------------------------------------------------------------------------------------------
class FlashAttentionPytorch(torch.autograd.Function):
    Q_TILE_SIZE = 16
    K_TILE_SIZE = 16

    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        B, n_q, d = Q.shape
        n_k = K.shape[-2]
        Bq, Bk = FlashAttentionPytorch.Q_TILE_SIZE, FlashAttentionPytorch.K_TILE_SIZE
        scale = 1.0 / math.sqrt(d)

        O = torch.empty_like(Q)
        L = torch.empty((B, n_q), device=Q.device, dtype=torch.float32)

        for i in range(_cdiv(n_q, Bq)):
            q_lo, q_hi = i * Bq, min((i + 1) * Bq, n_q)
            Qi = Q[:, q_lo:q_hi, :].float()
            rows = q_hi - q_lo
            O_acc = torch.zeros((B, rows, d), device=Q.device, dtype=torch.float32)
            l = torch.zeros((B, rows), device=Q.device, dtype=torch.float32)
            m = torch.full((B, rows), float("-inf"), device=Q.device, dtype=torch.float32)

            for j in range(_cdiv(n_k, Bk)):
                k_lo, k_hi = j * Bk, min((j + 1) * Bk, n_k)
                if is_causal and k_lo > q_hi - 1:
                    break  # the whole key tile lies above the diagonal
                Kj = K[:, k_lo:k_hi, :].float()
                Vj = V[:, k_lo:k_hi, :].float()

                S = torch.matmul(Qi, Kj.transpose(-1, -2)) * scale  # (B, rows, cols)
                if is_causal:
                    q_idx = torch.arange(q_lo, q_hi, device=Q.device)[:, None]
                    k_idx = torch.arange(k_lo, k_hi, device=Q.device)[None, :]
                    S = S + torch.where(q_idx >= k_idx, 0.0, MASK_VALUE)

                m_new = torch.maximum(m, S.amax(dim=-1))
                P_tilde = torch.exp(S - m_new[..., None])
                alpha = torch.exp(m - m_new)  # rescales the old statistics
                l = alpha * l + P_tilde.sum(dim=-1)
                O_acc = alpha[..., None] * O_acc + torch.matmul(P_tilde, Vj)
                m = m_new

            O[:, q_lo:q_hi, :] = (O_acc / l[..., None]).to(Q.dtype)
            L[:, q_lo:q_hi] = m + torch.log(l)

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = flash_backward(Q, K, V, O, dO, L, ctx.is_causal)
        return dQ, dK, dV, None


# ---------------------------------------------------------------------------------------------
# (b, c) Triton forward kernel with optional causal masking
# ---------------------------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def flash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr,
        O_ptr, L_ptr,
        stride_qb, stride_qq, stride_qd,
        stride_kb, stride_kk, stride_kd,
        stride_vb, stride_vk, stride_vd,
        stride_ob, stride_oq, stride_od,
        stride_lb, stride_lq,
        N_QUERIES, N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        query_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb,
            shape=(N_QUERIES, D), strides=(stride_qq, stride_qd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb,
            shape=(N_KEYS, D), strides=(stride_kk, stride_kd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb,
            shape=(N_KEYS, D), strides=(stride_vk, stride_vd),
            offsets=(0, 0),
            block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        O_block_ptr = tl.make_block_ptr(
            O_ptr + batch_index * stride_ob,
            shape=(N_QUERIES, D), strides=(stride_oq, stride_od),
            offsets=(query_tile_index * Q_TILE_SIZE, 0),
            block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES,), strides=(stride_lq,),
            offsets=(query_tile_index * Q_TILE_SIZE,),
            block_shape=(Q_TILE_SIZE,), order=(0,),
        )

        Q_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

        O_acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
        l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
        m = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

        q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

        # With causal masking, key tiles that start after the last query of this tile are skipped.
        if is_causal:
            n_key_tiles = tl.cdiv(tl.minimum((query_tile_index + 1) * Q_TILE_SIZE, N_KEYS), K_TILE_SIZE)
        else:
            n_key_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)

        for j in range(n_key_tiles):
            K_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

            S = tl.dot(Q_tile, tl.trans(K_tile)) * scale  # (Bq, Bk), fp32
            k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            if is_causal:
                S = S + tl.where(q_idx[:, None] >= k_idx[None, :], 0.0, -1.0e6)
            S = tl.where(k_idx[None, :] < N_KEYS, S, float("-inf"))  # padding keys contribute nothing

            m_new = tl.maximum(m, tl.max(S, axis=1))
            P_tilde = tl.exp(S - m_new[:, None])
            alpha = tl.exp(m - m_new)
            l = alpha * l + tl.sum(P_tilde, axis=1)
            O_acc = O_acc * alpha[:, None]
            O_acc = tl.dot(P_tilde.to(V_tile.dtype), V_tile, acc=O_acc)
            m = m_new

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        O_out = O_acc / l[:, None]
        L_out = m + tl.log(l)
        tl.store(O_block_ptr, O_out.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
        tl.store(L_block_ptr, L_out, boundary_check=(0,))

    # -----------------------------------------------------------------------------------------
    # Optional Triton backward: one kernel for dK, dV (loop over query tiles) and one for dQ
    # (loop over key tiles). Splitting the work this way avoids atomic adds.
    # -----------------------------------------------------------------------------------------
    @triton.jit
    def flash_bwd_dkdv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, Dvec_ptr,
        dK_ptr, dV_ptr,
        stride_qb, stride_qq, stride_qd,
        stride_kb, stride_kk, stride_kd,
        stride_vb, stride_vk, stride_vd,
        stride_dob, stride_doq, stride_dod,
        stride_lb, stride_lq,
        stride_db, stride_dq,
        stride_dkb, stride_dkk, stride_dkd,
        stride_dvb, stride_dvk, stride_dvd,
        N_QUERIES, N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        key_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb, shape=(N_KEYS, D), strides=(stride_kk, stride_kd),
            offsets=(key_tile_index * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb, shape=(N_KEYS, D), strides=(stride_vk, stride_vd),
            offsets=(key_tile_index * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        K_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        k_idx = key_tile_index * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)

        # Causal: query tiles that end before this key tile starts see none of its keys.
        if is_causal:
            start_q_tile = (key_tile_index * K_TILE_SIZE) // Q_TILE_SIZE
        else:
            start_q_tile = 0

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb, shape=(N_QUERIES, D), strides=(stride_qq, stride_qd),
            offsets=(start_q_tile * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        dO_block_ptr = tl.make_block_ptr(
            dO_ptr + batch_index * stride_dob, shape=(N_QUERIES, D), strides=(stride_doq, stride_dod),
            offsets=(start_q_tile * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb, shape=(N_QUERIES,), strides=(stride_lq,),
            offsets=(start_q_tile * Q_TILE_SIZE,), block_shape=(Q_TILE_SIZE,), order=(0,),
        )
        Dv_block_ptr = tl.make_block_ptr(
            Dvec_ptr + batch_index * stride_db, shape=(N_QUERIES,), strides=(stride_dq,),
            offsets=(start_q_tile * Q_TILE_SIZE,), block_shape=(Q_TILE_SIZE,), order=(0,),
        )

        dK_acc = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
        dV_acc = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)

        for i in range(start_q_tile, tl.cdiv(N_QUERIES, Q_TILE_SIZE)):
            Q_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
            dO_tile = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
            L_tile = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
            Dv_tile = tl.load(Dv_block_ptr, boundary_check=(0,), padding_option="zero")

            q_idx = i * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            S = tl.dot(Q_tile, tl.trans(K_tile)) * scale
            if is_causal:
                S = S + tl.where(q_idx[:, None] >= k_idx[None, :], 0.0, -1.0e6)
            P = tl.exp(S - L_tile[:, None])
            P = tl.where((q_idx[:, None] < N_QUERIES) & (k_idx[None, :] < N_KEYS), P, 0.0)

            dV_acc = tl.dot(tl.trans(P).to(dO_tile.dtype), dO_tile, acc=dV_acc)
            dP = tl.dot(dO_tile, tl.trans(V_tile))
            dS = P * (dP - Dv_tile[:, None]) * scale
            dK_acc = tl.dot(tl.trans(dS).to(Q_tile.dtype), Q_tile, acc=dK_acc)

            Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
            dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
            L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))
            Dv_block_ptr = Dv_block_ptr.advance((Q_TILE_SIZE,))

        dK_block_ptr = tl.make_block_ptr(
            dK_ptr + batch_index * stride_dkb, shape=(N_KEYS, D), strides=(stride_dkk, stride_dkd),
            offsets=(key_tile_index * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        dV_block_ptr = tl.make_block_ptr(
            dV_ptr + batch_index * stride_dvb, shape=(N_KEYS, D), strides=(stride_dvk, stride_dvd),
            offsets=(key_tile_index * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        tl.store(dK_block_ptr, dK_acc.to(dK_block_ptr.type.element_ty), boundary_check=(0, 1))
        tl.store(dV_block_ptr, dV_acc.to(dV_block_ptr.type.element_ty), boundary_check=(0, 1))

    @triton.jit
    def flash_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, Dvec_ptr,
        dQ_ptr,
        stride_qb, stride_qq, stride_qd,
        stride_kb, stride_kk, stride_kd,
        stride_vb, stride_vk, stride_vd,
        stride_dob, stride_doq, stride_dod,
        stride_lb, stride_lq,
        stride_db, stride_dq,
        stride_dqb, stride_dqq, stride_dqd,
        N_QUERIES, N_KEYS,
        scale,
        D: tl.constexpr,
        Q_TILE_SIZE: tl.constexpr,
        K_TILE_SIZE: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        query_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)

        Q_block_ptr = tl.make_block_ptr(
            Q_ptr + batch_index * stride_qb, shape=(N_QUERIES, D), strides=(stride_qq, stride_qd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        dO_block_ptr = tl.make_block_ptr(
            dO_ptr + batch_index * stride_dob, shape=(N_QUERIES, D), strides=(stride_doq, stride_dod),
            offsets=(query_tile_index * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb, shape=(N_QUERIES,), strides=(stride_lq,),
            offsets=(query_tile_index * Q_TILE_SIZE,), block_shape=(Q_TILE_SIZE,), order=(0,),
        )
        Dv_block_ptr = tl.make_block_ptr(
            Dvec_ptr + batch_index * stride_db, shape=(N_QUERIES,), strides=(stride_dq,),
            offsets=(query_tile_index * Q_TILE_SIZE,), block_shape=(Q_TILE_SIZE,), order=(0,),
        )
        K_block_ptr = tl.make_block_ptr(
            K_ptr + batch_index * stride_kb, shape=(N_KEYS, D), strides=(stride_kk, stride_kd),
            offsets=(0, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )
        V_block_ptr = tl.make_block_ptr(
            V_ptr + batch_index * stride_vb, shape=(N_KEYS, D), strides=(stride_vk, stride_vd),
            offsets=(0, 0), block_shape=(K_TILE_SIZE, D), order=(1, 0),
        )

        Q_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
        dO_tile = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option="zero")
        L_tile = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
        Dv_tile = tl.load(Dv_block_ptr, boundary_check=(0,), padding_option="zero")
        q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

        dQ_acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

        if is_causal:
            n_key_tiles = tl.cdiv(tl.minimum((query_tile_index + 1) * Q_TILE_SIZE, N_KEYS), K_TILE_SIZE)
        else:
            n_key_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)

        for j in range(n_key_tiles):
            K_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")
            k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)

            S = tl.dot(Q_tile, tl.trans(K_tile)) * scale
            if is_causal:
                S = S + tl.where(q_idx[:, None] >= k_idx[None, :], 0.0, -1.0e6)
            P = tl.exp(S - L_tile[:, None])
            P = tl.where(k_idx[None, :] < N_KEYS, P, 0.0)
            dP = tl.dot(dO_tile, tl.trans(V_tile))
            dS = P * (dP - Dv_tile[:, None]) * scale
            dQ_acc = tl.dot(dS.to(K_tile.dtype), K_tile, acc=dQ_acc)

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        dQ_block_ptr = tl.make_block_ptr(
            dQ_ptr + batch_index * stride_dqb, shape=(N_QUERIES, D), strides=(stride_dqq, stride_dqd),
            offsets=(query_tile_index * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D), order=(1, 0),
        )
        tl.store(dQ_block_ptr, dQ_acc.to(dQ_block_ptr.type.element_ty), boundary_check=(0, 1))


def _fwd_tiles(n_q: int, n_k: int, d: int, dtype: torch.dtype) -> tuple[int, int]:
    """Tile-size heuristic for an H100. Override with FLASH_FWD_TILES="Bq,Bk"."""
    env = os.environ.get("FLASH_FWD_TILES")
    if env:
        bq, bk = (int(x) for x in env.split(","))
    elif dtype == torch.float32:
        bq, bk = (64, 64) if d <= 64 else (64, 32)
    else:
        bq, bk = (128, 64) if d <= 64 else (128, 32)
    bq = max(16, min(bq, triton.next_power_of_2(n_q)))
    bk = max(16, min(bk, triton.next_power_of_2(n_k)))
    return bq, bk


def _bwd_tiles(n_q: int, n_k: int, d: int, dtype: torch.dtype) -> tuple[int, int]:
    env = os.environ.get("FLASH_BWD_TILES")
    if env:
        bq, bk = (int(x) for x in env.split(","))
    elif dtype == torch.float32:
        bq, bk = (32, 32) if d >= 128 else (64, 64)
    else:
        bq, bk = (64, 64) if d >= 128 else (64, 128)
    bq = max(16, min(bq, triton.next_power_of_2(n_q)))
    bk = max(16, min(bk, triton.next_power_of_2(n_k)))
    return bq, bk


def _launch_with_fallback(launch, bq: int, bk: int):
    """Launch a kernel; if the tiles need more shared memory than the GPU has, halve them and retry."""
    while True:
        try:
            return launch(bq, bk)
        except Exception as err:  # triton.runtime.errors.OutOfResources and friends
            if "OutOfResources" not in type(err).__name__ and "out of resource" not in str(err).lower():
                raise
            if bq <= 16 and bk <= 16:
                raise
            if bq >= bk and bq > 16:
                bq //= 2
            else:
                bk //= 2


def _triton_forward(Q, K, V, is_causal: bool):
    assert HAS_TRITON, "Triton is not installed"
    assert Q.dim() == 3, "expected (batch, seq, d)"
    Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()
    B, n_q, d = Q.shape
    n_k = K.shape[-2]
    O = torch.empty_like(Q)
    L = torch.empty((B, n_q), device=Q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(d)

    def launch(bq, bk):
        flash_fwd_kernel[(_cdiv(n_q, bq), B)](
            Q, K, V, O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            n_q, n_k, scale,
            D=d, Q_TILE_SIZE=bq, K_TILE_SIZE=bk, is_causal=is_causal,
            num_warps=8 if bq >= 128 else 4,
        )

    _launch_with_fallback(launch, *_fwd_tiles(n_q, n_k, d, Q.dtype))
    return O, L


def _triton_backward(Q, K, V, O, dO, L, is_causal: bool):
    Q, K, V, O, dO = (t.contiguous() for t in (Q, K, V, O, dO))
    B, n_q, d = Q.shape
    n_k = K.shape[-2]
    scale = 1.0 / math.sqrt(d)
    Dvec = (O.float() * dO.float()).sum(dim=-1).contiguous()  # (B, N_q)
    dQ, dK, dV = torch.empty_like(Q), torch.empty_like(K), torch.empty_like(V)
    common = (
        Q.stride(0), Q.stride(1), Q.stride(2),
        K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        dO.stride(0), dO.stride(1), dO.stride(2),
        L.stride(0), L.stride(1),
        Dvec.stride(0), Dvec.stride(1),
    )

    def launch_dkdv(bq, bk):
        flash_bwd_dkdv_kernel[(_cdiv(n_k, bk), B)](
            Q, K, V, dO, L, Dvec, dK, dV, *common,
            dK.stride(0), dK.stride(1), dK.stride(2),
            dV.stride(0), dV.stride(1), dV.stride(2),
            n_q, n_k, scale, D=d, Q_TILE_SIZE=bq, K_TILE_SIZE=bk, is_causal=is_causal,
            num_warps=8 if max(bq, bk) >= 128 else 4,
        )

    def launch_dq(bq, bk):
        # the dQ kernel keeps a query tile resident, so swap the roles of the tile sizes
        flash_bwd_dq_kernel[(_cdiv(n_q, bk), B)](
            Q, K, V, dO, L, Dvec, dQ, *common,
            dQ.stride(0), dQ.stride(1), dQ.stride(2),
            n_q, n_k, scale, D=d, Q_TILE_SIZE=bk, K_TILE_SIZE=bq, is_causal=is_causal,
            num_warps=8 if max(bq, bk) >= 128 else 4,
        )

    bq, bk = _bwd_tiles(n_q, n_k, d, Q.dtype)
    _launch_with_fallback(launch_dkdv, bq, bk)
    _launch_with_fallback(launch_dq, bq, bk)
    return dQ, dK, dV


class FlashAttentionTriton(torch.autograd.Function):
    """Triton forward; backward via the compiled PyTorch recomputation (Eqs. 13-19)."""

    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        O, L = _triton_forward(Q, K, V, is_causal)
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = flash_backward(Q, K, V, O, dO, L, ctx.is_causal)
        return dQ, dK, dV, None


class FlashAttentionTritonFull(torch.autograd.Function):
    """Triton forward and Triton backward kernels (memory stays linear in sequence length)."""

    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        O, L = _triton_forward(Q, K, V, is_causal)
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        dQ, dK, dV = _triton_backward(Q, K, V, O, dO, L, ctx.is_causal)
        return dQ, dK, dV, None
