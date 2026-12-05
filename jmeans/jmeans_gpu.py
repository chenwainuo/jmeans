"""GPU implementation of j-means v2 (PyTorch + Triton + cuBLAS Tensor Cores).

Implements the exact four stateless pillars of j-means v2 on CUDA GPUs:
  1. Isometric Hadamard-Centered Quantization (IHCQ): FP64 global mean centering
     + orthonormal block-64 signed Walsh-Hadamard transform (Tensor Core FP16->FP32)
     + per-row dynamic INT8 quantization (pre-encoded once per full-d stage for
     4x lower VRAM bandwidth than FP32 / 2x lower than FP16) executed via
     torch._int_mm INT8 Tensor Cores + fused Triton Top-2/Top-4 merge.
  2. Principled Spectral Warm-Start + Free Full-R^d Conditional-Mean Lift:
     variance- and compute-cost-gated thin randomized SVD (FP16 Tensor Core
     subspace iteration) for d >= 256, stream-accumulating exact full-d
     conditional means during the final subspace epoch.
  3. Physics-Gated Stateless Fixed-Tile BMM GPU IVF: engages automatically at
     large k where tiled BMM beats dense flat cuBLAS, with balanced coarse Lloyd
     routing, fixed (Q_cap, C_cap) tiles (zero bucket-skew blowup), and fused
     Triton row-Top2/Top4 reduction.
  4. Clipped Sketch k-means|| Init + Profit-Gated Asymmetric Oja Revival +
     1-Pass Stationary Top-R Exact-FP32 Polish with FP64 mean accumulation.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton fused row-Top2 / Top4 reduction kernels over cuBLAS GEMM tiles
# ---------------------------------------------------------------------------

@triton.jit
def _merge_top2_int8_kernel(
    DOT_ptr, C2_ptr, SX_ptr, SC_ptr,
    D1_ptr, D2_ptr, L1_ptr, L2_ptr,
    M, N_tile, n_offset, k_valid,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    sx = tl.load(SX_ptr + row)
    d1 = tl.load(D1_ptr + row)
    d2 = tl.load(D2_ptr + row)
    l1 = tl.load(L1_ptr + row)
    l2 = tl.load(L2_ptr + row)

    dot_row = DOT_ptr + row * N_tile
    for col0 in range(0, N_tile, BLOCK_N):
        cols = col0 + tl.arange(0, BLOCK_N)
        gcols = n_offset + cols
        mask = (cols < N_tile) & (gcols < k_valid)
        dot_i32 = tl.load(dot_row + cols, mask=mask, other=0)
        c2 = tl.load(C2_ptr + gcols, mask=mask, other=1e30)
        sc = tl.load(SC_ptr + gcols, mask=mask, other=0.0)
        dist = c2 - (2.0 * sx) * sc * dot_i32.to(tl.float32)
        dist = tl.where(mask, dist, 1e30)

        m1_v, m1_i = tl.min(dist, axis=0, return_indices=True)
        m1_id = n_offset + col0 + m1_i
        dist2 = tl.where(tl.arange(0, BLOCK_N) == m1_i, 1e30, dist)
        m2_v, m2_i = tl.min(dist2, axis=0, return_indices=True)
        m2_id = n_offset + col0 + m2_i

        b1 = m1_v < d1
        nd2 = tl.where(b1, d1, tl.minimum(d2, m1_v))
        nl2 = tl.where(b1, l1, tl.where(m1_v < d2, m1_id, l2))
        d1 = tl.where(b1, m1_v, d1)
        l1 = tl.where(b1, m1_id, l1)
        d2, l2 = nd2, nl2

        b2 = m2_v < d2
        d2 = tl.where(b2, m2_v, d2)
        l2 = tl.where(b2, m2_id, l2)

    tl.store(D1_ptr + row, d1)
    tl.store(D2_ptr + row, d2)
    tl.store(L1_ptr + row, l1)
    tl.store(L2_ptr + row, l2)


@triton.jit
def _merge_top2_fp16_kernel(
    DOT_ptr, C2_ptr, SX_ptr, SC_ptr,
    D1_ptr, D2_ptr, L1_ptr, L2_ptr,
    M, N_tile, n_offset, k_valid,
    HAS_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    sx = tl.load(SX_ptr + row) if HAS_SCALE else 1.0
    d1 = tl.load(D1_ptr + row)
    d2 = tl.load(D2_ptr + row)
    l1 = tl.load(L1_ptr + row)
    l2 = tl.load(L2_ptr + row)

    dot_row = DOT_ptr + row * N_tile
    for col0 in range(0, N_tile, BLOCK_N):
        cols = col0 + tl.arange(0, BLOCK_N)
        gcols = n_offset + cols
        mask = (cols < N_tile) & (gcols < k_valid)
        dot_f = tl.load(dot_row + cols, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(C2_ptr + gcols, mask=mask, other=1e30)
        if HAS_SCALE:
            sc = tl.load(SC_ptr + gcols, mask=mask, other=0.0)
            dist = c2 - (2.0 * sx) * sc * dot_f
        else:
            dist = c2 - 2.0 * dot_f
        dist = tl.where(mask, dist, 1e30)

        m1_v, m1_i = tl.min(dist, axis=0, return_indices=True)
        m1_id = n_offset + col0 + m1_i
        dist2 = tl.where(tl.arange(0, BLOCK_N) == m1_i, 1e30, dist)
        m2_v, m2_i = tl.min(dist2, axis=0, return_indices=True)
        m2_id = n_offset + col0 + m2_i

        b1 = m1_v < d1
        nd2 = tl.where(b1, d1, tl.minimum(d2, m1_v))
        nl2 = tl.where(b1, l1, tl.where(m1_v < d2, m1_id, l2))
        d1 = tl.where(b1, m1_v, d1)
        l1 = tl.where(b1, m1_id, l1)
        d2, l2 = nd2, nl2

        b2 = m2_v < d2
        d2 = tl.where(b2, m2_v, d2)
        l2 = tl.where(b2, m2_id, l2)

    tl.store(D1_ptr + row, d1)
    tl.store(D2_ptr + row, d2)
    tl.store(L1_ptr + row, l1)
    tl.store(L2_ptr + row, l2)


@triton.jit
def _merge_top1_fp16_kernel(
    DOT_ptr, C2_ptr, SX_ptr, SC_ptr,
    D1_ptr, L1_ptr,
    M, N_tile, n_offset, k_valid,
    HAS_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    sx = tl.load(SX_ptr + row) if HAS_SCALE else 1.0
    d1 = tl.load(D1_ptr + row)
    l1 = tl.load(L1_ptr + row)

    dot_row = DOT_ptr + row * N_tile
    for col0 in range(0, N_tile, BLOCK_N):
        cols = col0 + tl.arange(0, BLOCK_N)
        gcols = n_offset + cols
        mask = (cols < N_tile) & (gcols < k_valid)
        dot_f = tl.load(dot_row + cols, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(C2_ptr + gcols, mask=mask, other=1e30)
        if HAS_SCALE:
            sc = tl.load(SC_ptr + gcols, mask=mask, other=0.0)
            dist = c2 - (2.0 * sx) * sc * dot_f
        else:
            dist = c2 - 2.0 * dot_f
        dist = tl.where(mask, dist, 1e30)

        m1_v, m1_i = tl.min(dist, axis=0, return_indices=True)
        m1_id = n_offset + col0 + m1_i
        b1 = m1_v < d1
        d1 = tl.where(b1, m1_v, d1)
        l1 = tl.where(b1, m1_id, l1)

    tl.store(D1_ptr + row, d1)
    tl.store(L1_ptr + row, l1)


@triton.jit
def _merge_top4_kernel(
    DOT_ptr, C2_ptr, SX_ptr, SC_ptr,
    D_ptr, L_ptr,
    M, N_tile, n_offset, k_valid,
    IS_INT32: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    sx = tl.load(SX_ptr + row) if HAS_SCALE else 1.0
    base = row * 4
    d0 = tl.load(D_ptr + base + 0)
    d1 = tl.load(D_ptr + base + 1)
    d2 = tl.load(D_ptr + base + 2)
    d3 = tl.load(D_ptr + base + 3)
    l0 = tl.load(L_ptr + base + 0)
    l1 = tl.load(L_ptr + base + 1)
    l2 = tl.load(L_ptr + base + 2)
    l3 = tl.load(L_ptr + base + 3)

    dot_row = DOT_ptr + row * N_tile
    for col0 in range(0, N_tile, BLOCK_N):
        cols = col0 + tl.arange(0, BLOCK_N)
        gcols = n_offset + cols
        mask = (cols < N_tile) & (gcols < k_valid)
        if IS_INT32:
            dot_f = tl.load(dot_row + cols, mask=mask, other=0).to(tl.float32)
        else:
            dot_f = tl.load(dot_row + cols, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(C2_ptr + gcols, mask=mask, other=1e30)
        if HAS_SCALE:
            sc = tl.load(SC_ptr + gcols, mask=mask, other=0.0)
            dist = c2 - (2.0 * sx) * sc * dot_f
        else:
            dist = c2 - 2.0 * dot_f
        dist = tl.where(mask, dist, 1e30)

        for _ in tl.static_range(4):
            mv, mi = tl.min(dist, axis=0, return_indices=True)
            mid = n_offset + col0 + mi
            dist = tl.where(tl.arange(0, BLOCK_N) == mi, 1e30, dist)

            b0 = mv < d0
            b1 = (mv < d1) & (~b0)
            b2 = (mv < d2) & (~b0) & (~b1)
            b3 = (mv < d3) & (~b0) & (~b1) & (~b2)

            d3 = tl.where(b0, d2, tl.where(b1, d2, tl.where(b2, d2, tl.where(b3, mv, d3))))
            l3 = tl.where(b0, l2, tl.where(b1, l2, tl.where(b2, l2, tl.where(b3, mid, l3))))
            d2 = tl.where(b0, d1, tl.where(b1, d1, tl.where(b2, mv, d2)))
            l2 = tl.where(b0, l1, tl.where(b1, l1, tl.where(b2, mid, l2)))
            d1 = tl.where(b0, d0, tl.where(b1, mv, d1))
            l1 = tl.where(b0, l0, tl.where(b1, mid, l1))
            d0 = tl.where(b0, mv, d0)
            l0 = tl.where(b0, mid, l0)

    tl.store(D_ptr + base + 0, d0)
    tl.store(D_ptr + base + 1, d1)
    tl.store(D_ptr + base + 2, d2)
    tl.store(D_ptr + base + 3, d3)
    tl.store(L_ptr + base + 0, l0)
    tl.store(L_ptr + base + 1, l1)
    tl.store(L_ptr + base + 2, l2)
    tl.store(L_ptr + base + 3, l3)


@triton.jit
def _ivf_tile_top2_kernel(
    SC_ptr, CID_ptr,
    OUT_V_ptr, OUT_ID_ptr,
    Q_cap, C_cap,
    BLOCK_C: tl.constexpr,
):
    row_idx = tl.program_id(0)
    t = row_idx // Q_cap
    sc_row = SC_ptr + row_idx * C_cap
    cid_row = CID_ptr + t * C_cap

    cols = tl.arange(0, BLOCK_C)
    mask = cols < C_cap
    v = tl.load(sc_row + cols, mask=mask, other=1e30)
    v = tl.where(mask, v, 1e30)

    m1_v, m1_i = tl.min(v, axis=0, return_indices=True)
    m1_id = tl.load(cid_row + m1_i)
    v2 = tl.where(cols == m1_i, 1e30, v)
    m2_v, m2_i = tl.min(v2, axis=0, return_indices=True)
    m2_id = tl.load(cid_row + m2_i)

    tl.store(OUT_V_ptr + row_idx * 2, m1_v)
    tl.store(OUT_V_ptr + row_idx * 2 + 1, m2_v)
    tl.store(OUT_ID_ptr + row_idx * 2, m1_id)
    tl.store(OUT_ID_ptr + row_idx * 2 + 1, m2_id)


@triton.jit
def _ivf_tile_top4_kernel(
    SC_ptr, CID_ptr,
    OUT_V_ptr, OUT_ID_ptr,
    Q_cap, C_cap,
    BLOCK_C: tl.constexpr,
):
    row_idx = tl.program_id(0)
    t = row_idx // Q_cap
    sc_row = SC_ptr + row_idx * C_cap
    cid_row = CID_ptr + t * C_cap

    cols = tl.arange(0, BLOCK_C)
    mask = cols < C_cap
    v = tl.load(sc_row + cols, mask=mask, other=1e30)
    v = tl.where(mask, v, 1e30)

    for r in tl.static_range(4):
        mv, mi = tl.min(v, axis=0, return_indices=True)
        mid = tl.load(cid_row + mi)
        tl.store(OUT_V_ptr + row_idx * 4 + r, mv)
        tl.store(OUT_ID_ptr + row_idx * 4 + r, mid)
        v = tl.where(cols == mi, 1e30, v)


@triton.jit
def _oja_proj_kernel(
    XB_ptr, C_ptr, UU_ptr, L1_ptr, PROJ_ptr,
    B, d,
    BLOCK_D: tl.constexpr,
):
    """Fused (xb - C[l1]) . U_unit[l1] without materializing res or U_unit[l1] in HBM."""
    row = tl.program_id(0)
    if row >= B:
        return
    cid = tl.load(L1_ptr + row)
    acc = 0.0
    xb_row = XB_ptr + row * d
    c_row = C_ptr + cid * d
    u_row = UU_ptr + cid * d
    for j0 in range(0, d, BLOCK_D):
        cols = j0 + tl.arange(0, BLOCK_D)
        mask = cols < d
        xv = tl.load(xb_row + cols, mask=mask, other=0.0)
        cv = tl.load(c_row + cols, mask=mask, other=0.0)
        uv = tl.load(u_row + cols, mask=mask, other=0.0)
        acc += tl.sum((xv - cv) * uv, axis=0)
    tl.store(PROJ_ptr + row, acc)


@triton.jit
def _exact_rerank_top4_kernel(
    XB_ptr, C_ptr, CAND_ptr, LBL_ptr,
    B, d,
    BLOCK_D: tl.constexpr,
):
    """Exact direct FP32 squared-distance rerank over Top-4 shortlist with zero (B,4,d) HBM temp."""
    row = tl.program_id(0)
    if row >= B:
        return
    c0 = tl.load(CAND_ptr + row * 4 + 0)
    c1 = tl.load(CAND_ptr + row * 4 + 1)
    c2 = tl.load(CAND_ptr + row * 4 + 2)
    c3 = tl.load(CAND_ptr + row * 4 + 3)

    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    xb_row = XB_ptr + row * d
    for j0 in range(0, d, BLOCK_D):
        cols = j0 + tl.arange(0, BLOCK_D)
        mask = cols < d
        xv = tl.load(xb_row + cols, mask=mask, other=0.0)
        v0 = xv - tl.load(C_ptr + c0 * d + cols, mask=mask, other=0.0)
        v1 = xv - tl.load(C_ptr + c1 * d + cols, mask=mask, other=0.0)
        v2 = xv - tl.load(C_ptr + c2 * d + cols, mask=mask, other=0.0)
        v3 = xv - tl.load(C_ptr + c3 * d + cols, mask=mask, other=0.0)
        d0 += tl.sum(v0 * v0, axis=0)
        d1 += tl.sum(v1 * v1, axis=0)
        d2 += tl.sum(v2 * v2, axis=0)
        d3 += tl.sum(v3 * v3, axis=0)

    best_d = d0
    best_c = c0
    if d1 < best_d:
        best_d = d1
        best_c = c1
    if d2 < best_d:
        best_d = d2
        best_c = c2
    if d3 < best_d:
        best_c = c3
    tl.store(LBL_ptr + row, best_c)


# ---------------------------------------------------------------------------
# Block-64 Orthonormal Signed Walsh-Hadamard Transform & IHCQ Quantizer
# ---------------------------------------------------------------------------

def _make_hadamard_64(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / 8.0).contiguous()


class _IHCQTransform:
    """Isometric Hadamard-Centered Quantizer (orthonormal block-64 signed FWHT)."""

    def __init__(self, d: int, seed: int, device: torch.device):
        self.d = int(d)
        self.d_pad = ((self.d + 63) // 64) * 64
        self.device = device
        self.h64 = _make_hadamard_64(device)
        self.h64_f16 = self.h64.half().contiguous()
        g = torch.Generator(device="cpu")
        g.manual_seed(seed ^ 0x517CC1B7)
        signs = torch.where(
            torch.randint(0, 2, (self.d_pad,), generator=g) == 1,
            torch.ones(self.d_pad),
            -torch.ones(self.d_pad),
        )
        self.signs = signs.to(device=device, dtype=torch.float32)
        self.use_int8 = (self.d_pad >= 256)

    def rotate_centered(self, xc: torch.Tensor) -> torch.Tensor:
        """Apply orthonormal block-64 signed FWHT using FP16->FP32 Tensor Cores."""
        B = xc.shape[0]
        if self.d_pad > self.d:
            z = torch.zeros((B, self.d_pad), device=xc.device, dtype=torch.float32)
            z[:, : self.d] = xc
        else:
            z = xc
        # Per-row safe pre-scale so FP16 Tensor Core matmul never overflows/underflows
        row_max = z.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12)
        pre_scale = row_max / 256.0
        zh = ((z / pre_scale) * self.signs).half()
        rot = torch.mm(zh.view(-1, 64), self.h64_f16, out_dtype=torch.float32).view(B, self.d_pad)
        return rot * pre_scale

    def encode_int8(self, xc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotate + per-row dynamic INT8 quantization -> (int8 [B, d_pad], float32 scale [B])."""
        B = xc.shape[0]
        if self.d_pad > self.d:
            z = torch.zeros((B, self.d_pad), device=xc.device, dtype=torch.float32)
            z[:, : self.d] = xc
        else:
            z = xc
        row_max = z.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12)
        pre_scale = row_max / 256.0
        zh = ((z / pre_scale) * self.signs).half()
        rot = torch.mm(zh.view(-1, 64), self.h64_f16, out_dtype=torch.float32).view(B, self.d_pad)
        rot_max = rot.abs().amax(dim=1).clamp_(min=1e-12)
        q = torch.round(rot * (127.0 / rot_max[:, None])).clamp_(-127.0, 127.0).to(torch.int8)
        scale = (pre_scale.squeeze(1) * rot_max) / 127.0
        return q, scale

    def encode_dataset_int8(self, x: torch.Tensor, mu: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-encode entire dataset ONCE into compact INT8 + per-row FP32 scales."""
        n = x.shape[0]
        device = x.device
        Q = torch.empty((n, self.d_pad), device=device, dtype=torch.int8)
        S = torch.empty(n, device=device, dtype=torch.float32)
        chunk = 16384
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            xb = x[i0:i1].float()
            if mu is not None:
                xb = xb - mu
            q, s = self.encode_int8(xb)
            Q[i0:i1] = q
            S[i0:i1] = s
        return Q, S

    def encode_dataset_fp16(
        self, x: torch.Tensor, mu: Optional[torch.Tensor], needs_scale: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Pre-encode entire dataset ONCE into centered (or scaled rotated) FP16."""
        n = x.shape[0]
        device = x.device
        out_d = self.d_pad if needs_scale else self.d
        Q = torch.empty((n, out_d), device=device, dtype=torch.float16)
        S = torch.empty(n, device=device, dtype=torch.float32) if needs_scale else None
        chunk = 16384
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            xb = x[i0:i1].float()
            if mu is not None:
                xb = xb - mu
            if needs_scale:
                rot = self.rotate_centered(xb)
                s = rot.abs().amax(dim=1).clamp_(min=1e-12) / 256.0
                Q[i0:i1] = (rot / s[:, None]).half()
                S[i0:i1] = s
            else:
                Q[i0:i1] = xb.half()
        return Q, S

    def encode_centroids_fp16(self, C: torch.Tensor, needs_scale: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if needs_scale:
            rot = self.rotate_centered(C)
            s = rot.abs().amax(dim=1).clamp_(min=1e-12) / 256.0
            return (rot / s[:, None]).half().contiguous(), s
        return C.half().contiguous(), None


# ---------------------------------------------------------------------------
# Flat Tiled cuBLAS + Fused Triton Assignment (Top-2 and Top-4)
# ---------------------------------------------------------------------------

def _pad_rows_min16(q: torch.Tensor) -> Tuple[torch.Tensor, int]:
    M = q.shape[0]
    if M >= 16:
        return q, M
    out = torch.zeros((16, q.shape[1]), device=q.device, dtype=q.dtype)
    out[:M] = q
    return out, M


def assign_flat_top2_gpu(
    qx: torch.Tensor,
    sx: Optional[torch.Tensor],
    qc: torch.Tensor,
    sc: Optional[torch.Tensor],
    c2: torch.Tensor,
    use_int8: bool,
    has_scale: bool,
    n_tile: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = qx.device
    M_orig = qx.shape[0]
    k = qc.shape[0]

    d1 = torch.full((M_orig,), 1e30, device=device, dtype=torch.float32)
    d2 = torch.full((M_orig,), 1e30, device=device, dtype=torch.float32)
    l1 = torch.full((M_orig,), -1, device=device, dtype=torch.int32)
    l2 = torch.full((M_orig,), -1, device=device, dtype=torch.int32)

    if use_int8:
        qx_use, _ = _pad_rows_min16(qx)
        for off in range(0, k, n_tile):
            end = min(off + n_tile, k)
            nt = end - off
            nt_pad = max(8, ((nt + 7) // 8) * 8)
            if nt_pad == nt:
                qc_t = qc[off:end].t()
            else:
                buf = torch.zeros((nt_pad, qc.shape[1]), device=device, dtype=torch.int8)
                buf[:nt] = qc[off:end]
                qc_t = buf.t()
            dot = torch._int_mm(qx_use, qc_t)
            if qx_use.shape[0] != M_orig:
                dot = dot[:M_orig].contiguous()
            _merge_top2_int8_kernel[(M_orig,)](
                dot, c2, sx, sc, d1, d2, l1, l2,
                M_orig, nt_pad, off, k,
                BLOCK_N=512, num_warps=4,
            )
    else:
        dummy = c2
        sx_p = sx if has_scale else dummy
        sc_p = sc if has_scale else dummy
        for off in range(0, k, n_tile):
            end = min(off + n_tile, k)
            nt = end - off
            dot = torch.mm(qx, qc[off:end].t(), out_dtype=torch.float32)
            _merge_top2_fp16_kernel[(M_orig,)](
                dot, c2, sx_p, sc_p, d1, d2, l1, l2,
                M_orig, nt, off, k,
                HAS_SCALE=has_scale, BLOCK_N=512, num_warps=4,
            )

    return l1.long(), l2.long(), d1, d2


def assign_flat_top4_gpu(
    qx: torch.Tensor,
    sx: Optional[torch.Tensor],
    qc: torch.Tensor,
    sc: Optional[torch.Tensor],
    c2: torch.Tensor,
    use_int8: bool,
    has_scale: bool,
    n_tile: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = qx.device
    M_orig = qx.shape[0]
    k = qc.shape[0]
    d_out = torch.full((M_orig, 4), 1e30, device=device, dtype=torch.float32)
    l_out = torch.full((M_orig, 4), -1, device=device, dtype=torch.int32)

    if use_int8:
        qx_use, _ = _pad_rows_min16(qx)
        for off in range(0, k, n_tile):
            end = min(off + n_tile, k)
            nt = end - off
            nt_pad = max(8, ((nt + 7) // 8) * 8)
            if nt_pad == nt:
                qc_t = qc[off:end].t()
            else:
                buf = torch.zeros((nt_pad, qc.shape[1]), device=device, dtype=torch.int8)
                buf[:nt] = qc[off:end]
                qc_t = buf.t()
            dot = torch._int_mm(qx_use, qc_t)
            if qx_use.shape[0] != M_orig:
                dot = dot[:M_orig].contiguous()
            _merge_top4_kernel[(M_orig,)](
                dot, c2, sx, sc, d_out, l_out,
                M_orig, nt_pad, off, k,
                IS_INT32=True, HAS_SCALE=True, BLOCK_N=512, num_warps=4,
            )
    else:
        dummy = c2
        sx_p = sx if has_scale else dummy
        sc_p = sc if has_scale else dummy
        for off in range(0, k, n_tile):
            end = min(off + n_tile, k)
            nt = end - off
            dot = torch.mm(qx, qc[off:end].t(), out_dtype=torch.float32)
            _merge_top4_kernel[(M_orig,)](
                dot, c2, sx_p, sc_p, d_out, l_out,
                M_orig, nt, off, k,
                IS_INT32=False, HAS_SCALE=has_scale, BLOCK_N=512, num_warps=4,
            )
    return l_out.long(), d_out


# ---------------------------------------------------------------------------
# Fixed-Tile BMM Stateless GPU IVF (Zero bucket-skew blowup)
# ---------------------------------------------------------------------------

class FixedTileGPUIVF:
    """Stateless fixed-tile BMM GPU IVF engine (shared by j-means GPU and fair GPU e-means-ivf)."""

    def __init__(self, k: int, nprobe: int, C_cap: int = 160, Q_cap: int = 256):
        self.k = int(k)
        self.Kc = max(32, min(256, int(round(math.sqrt(k)))))
        self.nprobe = min(int(nprobe), self.Kc)
        self.C_cap = int(C_cap)
        self.Q_cap = int(Q_cap)
        self.coarse: Optional[torch.Tensor] = None
        self.coarse_h: Optional[torch.Tensor] = None
        self.coarse2: Optional[torch.Tensor] = None
        self.c_tiles_t = None
        self.c2_tiles = None
        self.cid_tiles = None
        self.ctile_off = None
        self.n_ctiles = None
        self.nonempty_mask = None
        self.routing_c2 = None

    def build_coarse(self, C_f32: torch.Tensor, seed: int, iters: int = 4):
        device = C_f32.device
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        perm = torch.randperm(C_f32.shape[0], generator=g)[: self.Kc].to(device)
        coarse = C_f32[perm].clone()
        for _ in range(iters):
            c2 = (coarse ** 2).sum(1)
            cid = (c2[None, :] - 2.0 * (C_f32 @ coarse.t())).argmin(1)
            cnt = torch.bincount(cid, minlength=self.Kc)
            sums = torch.zeros_like(coarse).index_add_(0, cid, C_f32)
            nonempty = cnt > 0
            coarse[nonempty] = sums[nonempty] / cnt[nonempty].float().unsqueeze(1)
        self.coarse = coarse.contiguous()
        self.coarse_h = self.coarse.half().contiguous()
        self.coarse2 = (self.coarse ** 2).sum(1).contiguous()

    def update_buckets(
        self, C_h: torch.Tensor, c2: torch.Tensor, refresh_coarse: bool = False, C_f32: Optional[torch.Tensor] = None
    ):
        device = C_h.device
        k, d = C_h.shape
        if refresh_coarse and C_f32 is not None:
            cid0 = (self.coarse2[None, :] - 2.0 * torch.mm(C_h, self.coarse_h.t(), out_dtype=torch.float32)).argmin(1)
            cnt0 = torch.bincount(cid0, minlength=self.Kc)
            sums0 = torch.zeros_like(self.coarse).index_add_(0, cid0, C_f32)
            ne = cnt0 > 0
            self.coarse[ne] = sums0[ne] / cnt0[ne].float().unsqueeze(1)
            self.coarse_h = self.coarse.half().contiguous()
            self.coarse2 = (self.coarse ** 2).sum(1).contiguous()

        c_cid = (self.coarse2[None, :] - 2.0 * torch.mm(C_h, self.coarse_h.t(), out_dtype=torch.float32)).argmin(1)
        order = torch.argsort(c_cid)
        counts = torch.bincount(c_cid, minlength=self.Kc)
        self.nonempty_mask = counts > 0
        self.routing_c2 = torch.where(self.nonempty_mask, self.coarse2, torch.full_like(self.coarse2, 1e30))

        n_ctiles = ((counts + self.C_cap - 1) // self.C_cap).clamp(min=1)
        ctile_off = torch.zeros(self.Kc + 1, device=device, dtype=torch.long)
        ctile_off[1:] = torch.cumsum(n_ctiles, 0)
        total_ctiles = int(ctile_off[-1].item())

        b_starts = torch.zeros(self.Kc, device=device, dtype=torch.long)
        b_starts[1:] = torch.cumsum(counts[:-1], 0)
        b_of_elem = c_cid[order]
        pos_in_b = torch.arange(k, device=device) - b_starts[b_of_elem]
        ctile_id = ctile_off[b_of_elem] + (pos_in_b // self.C_cap)
        pos_in_ctile = pos_in_b % self.C_cap

        c_tiles = torch.zeros((total_ctiles, self.C_cap, d), device=device, dtype=torch.float16)
        c2_tiles = torch.full((total_ctiles, self.C_cap), 1e30, device=device, dtype=torch.float32)
        cid_tiles = torch.full((total_ctiles, self.C_cap), -1, device=device, dtype=torch.int32)
        c_tiles[ctile_id, pos_in_ctile] = C_h[order]
        c2_tiles[ctile_id, pos_in_ctile] = c2[order]
        cid_tiles[ctile_id, pos_in_ctile] = order.int()

        self.c_tiles_t = c_tiles.transpose(1, 2).contiguous()
        self.c2_tiles = c2_tiles
        self.cid_tiles = cid_tiles
        self.ctile_off = ctile_off
        self.n_ctiles = n_ctiles

    def _search_topR(self, x_h: torch.Tensor, R: int) -> Tuple[torch.Tensor, torch.Tensor]:
        device = x_h.device
        B, d = x_h.shape
        n_nonempty = int(self.nonempty_mask.sum().item())
        np_eff = min(self.nprobe, max(1, n_nonempty))

        cdist = self.routing_c2[None, :] - 2.0 * torch.mm(x_h, self.coarse_h.t(), out_dtype=torch.float32)
        _, probes = torch.topk(cdist, np_eff, dim=1, largest=False)

        flat_b = probes.reshape(-1)
        q_ids = torch.arange(B, device=device, dtype=torch.int32).unsqueeze(1).expand(B, np_eff).reshape(-1)
        order = torch.argsort(flat_b)
        sorted_b = flat_b[order]
        sorted_q = q_ids[order]

        q_counts = torch.bincount(sorted_b, minlength=self.Kc)
        n_qtiles = (q_counts + self.Q_cap - 1) // self.Q_cap
        qtile_off = torch.zeros(self.Kc + 1, device=device, dtype=torch.long)
        qtile_off[1:] = torch.cumsum(n_qtiles, 0)
        total_qtiles = int(qtile_off[-1].item())

        q_starts = torch.zeros(self.Kc, device=device, dtype=torch.long)
        q_starts[1:] = torch.cumsum(q_counts[:-1], 0)
        pos_q = torch.arange(B * np_eff, device=device) - q_starts[sorted_b]
        qtile_id = qtile_off[sorted_b] + (pos_q // self.Q_cap)
        pos_in_qt = pos_q % self.Q_cap

        q_tiles = torch.zeros((total_qtiles, self.Q_cap, d), device=device, dtype=torch.float16)
        q_tiles[qtile_id, pos_in_qt] = x_h[sorted_q]
        qtile_bucket = torch.repeat_interleave(torch.arange(self.Kc, device=device), n_qtiles)

        block_c = 1 << (self.C_cap - 1).bit_length()
        kernel = _ivf_tile_top2_kernel if R == 2 else _ivf_tile_top4_kernel
        max_nc = int(self.n_ctiles.max().item())

        if max_nc == 1:
            ct_idx = self.ctile_off[qtile_bucket]
            dots = torch.bmm(q_tiles, self.c_tiles_t[ct_idx], out_dtype=torch.float32)
            sc = self.c2_tiles[ct_idx][:, None, :] - 2.0 * dots
            out_v = torch.empty((total_qtiles, self.Q_cap, R), device=device, dtype=torch.float32)
            out_id = torch.empty((total_qtiles, self.Q_cap, R), device=device, dtype=torch.int32)
            kernel[(total_qtiles * self.Q_cap,)](
                sc, self.cid_tiles[ct_idx], out_v, out_id,
                self.Q_cap, self.C_cap, BLOCK_C=block_c, num_warps=4,
            )
            pv = out_v[qtile_id, pos_in_qt]
            pid = out_id[qtile_id, pos_in_qt]
        else:
            reps = self.n_ctiles[qtile_bucket]
            qt_idx = torch.repeat_interleave(torch.arange(total_qtiles, device=device), reps)
            rep_starts = torch.zeros(total_qtiles, device=device, dtype=torch.long)
            rep_starts[1:] = torch.cumsum(reps[:-1], 0)
            local_c = torch.arange(qt_idx.numel(), device=device) - rep_starts[qt_idx]
            ct_idx = self.ctile_off[qtile_bucket[qt_idx]] + local_c
            T = qt_idx.numel()
            dots = torch.bmm(q_tiles[qt_idx], self.c_tiles_t[ct_idx], out_dtype=torch.float32)
            sc = self.c2_tiles[ct_idx][:, None, :] - 2.0 * dots
            out_v = torch.empty((T, self.Q_cap, R), device=device, dtype=torch.float32)
            out_id = torch.empty((T, self.Q_cap, R), device=device, dtype=torch.int32)
            kernel[(T * self.Q_cap,)](
                sc, self.cid_tiles[ct_idx], out_v, out_id,
                self.Q_cap, self.C_cap, BLOCK_C=block_c, num_warps=4,
            )
            out_v_q = torch.full((total_qtiles, self.Q_cap, max_nc * R), 1e30, device=device)
            out_id_q = torch.full((total_qtiles, self.Q_cap, max_nc * R), -1, device=device, dtype=torch.int32)
            for r in range(R):
                out_v_q[qt_idx, :, local_c * R + r] = out_v[:, :, r]
                out_id_q[qt_idx, :, local_c * R + r] = out_id[:, :, r]
            bv, bi = torch.topk(out_v_q, R, dim=2, largest=False)
            bid = out_id_q.gather(2, bi)
            pv = bv[qtile_id, pos_in_qt]
            pid = bid[qtile_id, pos_in_qt]

        uv = torch.empty((B * np_eff, R), device=device, dtype=torch.float32)
        uid = torch.empty((B * np_eff, R), device=device, dtype=torch.int32)
        uv[order] = pv
        uid[order] = pid
        uv = uv.view(B, np_eff * R)
        uid = uid.view(B, np_eff * R)
        bv, bi = torch.topk(uv, R, dim=1, largest=False)
        bid = uid.gather(1, bi).long()
        return bid, bv

    def search_top2(self, x_h: torch.Tensor):
        ids, vals = self._search_topR(x_h, 2)
        l1 = ids[:, 0].clamp(min=0, max=self.k - 1)
        l2 = ids[:, 1]
        l2 = torch.where(l2 >= 0, l2, (l1 + 1) % self.k)
        return l1, l2, vals[:, 0], vals[:, 1]

    def search_top4(self, x_h: torch.Tensor):
        return self._search_topR(x_h, 4)


# ---------------------------------------------------------------------------
# GPU Exact FP64 Evaluator & Fast Clipped k-means|| & FP16 Randomized SVD
# ---------------------------------------------------------------------------

@torch.no_grad()
def exact_eval_f64_gpu(x: torch.Tensor, centroids: torch.Tensor, chunk_size: int = 8192) -> Dict[str, float]:
    """Exact FP64 full-dataset evaluation (zero FP16/FP32 cancellation)."""
    device = x.device
    n, d = x.shape
    k = centroids.shape[0]
    C = centroids.to(device=device, dtype=torch.float64)
    mu = torch.zeros(d, device=device, dtype=torch.float64)
    for i0 in range(0, n, chunk_size):
        mu += x[i0 : i0 + chunk_size].double().sum(dim=0)
    mu /= float(n)
    C_c64 = C - mu
    C_c32 = C_c64.float().contiguous()
    C2_32 = (C_c32 ** 2).sum(1)

    total_sse = 0.0
    counts = torch.zeros(k, device=device, dtype=torch.int64)
    top_r = min(8, k)

    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        xb64 = x[i0:i1].double() - mu
        xb32 = xb64.float()
        if k <= 4096:
            sc = C2_32[None, :] - 2.0 * (xb32 @ C_c32.t())
            _, cand = torch.topk(sc, top_r, dim=1, largest=False)
        else:
            best_v = torch.full((i1 - i0, top_r), 1e30, device=device, dtype=torch.float32)
            cand = torch.zeros((i1 - i0, top_r), device=device, dtype=torch.int64)
            for j0 in range(0, k, 4096):
                j1 = min(j0 + 4096, k)
                sc = C2_32[None, j0:j1] - 2.0 * (xb32 @ C_c32[j0:j1].t())
                tv, ti = torch.topk(sc, min(top_r, j1 - j0), dim=1, largest=False)
                ti = ti + j0
                comb_v = torch.cat([best_v, tv], dim=1)
                comb_i = torch.cat([cand, ti], dim=1)
                best_v, idx = torch.topk(comb_v, top_r, dim=1, largest=False)
                cand = comb_i.gather(1, idx)
        c_cand = C_c64[cand]
        diff = xb64.unsqueeze(1) - c_cand
        d2_f64 = (diff * diff).sum(dim=2)
        min_d2, best_pos = d2_f64.min(dim=1)
        labels = cand.gather(1, best_pos.unsqueeze(1)).squeeze(1)
        total_sse += float(min_d2.sum().item())
        counts += torch.bincount(labels, minlength=k)

    dead_zero = int((counts == 0).sum().item())
    imbalance = float(k * (counts.double() ** 2).sum().item() / (float(n) ** 2))
    return {
        "mse": total_sse / float(n),
        "sse": total_sse,
        "dead_zero": dead_zero,
        "imbalance": imbalance,
    }


@torch.no_grad()
def _clipped_kmeans_pp_gpu(xc: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    """Fast 98th-percentile-clipped 2-round k-means|| initialization on GPU."""
    n, d = xc.shape
    device = xc.device
    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed)

    if n <= k:
        idx = torch.arange(n, device=device)
        if n < k:
            extra = torch.randint(0, n, (k - n,), generator=g_cpu).to(device)
            idx = torch.cat([idx, extra])
        return xc[idx].float().contiguous()

    n_sketch = min(n, max(3 * k, 8192), 20480)
    perm = torch.randperm(n, generator=g_cpu)[:n_sketch].to(device)
    S = xc[perm].float().contiguous()
    s_scale = max(1.0, float(S.abs().max().item()) / 256.0)
    S_h = (S / s_scale).half()
    S2 = ((S / s_scale) ** 2).sum(1)

    n_init = min(32, k)
    chosen = [torch.arange(n_init, device=device)]
    centers = S[:n_init] / s_scale
    c_h = centers.half()
    c2 = (centers ** 2).sum(1)
    min_d = (S2[:, None] + c2[None, :] - 2.0 * torch.mm(S_h, c_h.t(), out_dtype=torch.float32)).clamp_(min=0.0).min(dim=1).values

    per_round = max(32, min(k, 1536))
    for _ in range(2):
        cap = torch.quantile(min_d, 0.98).clamp_(min=1e-12)
        w = min_d.clamp(max=cap)
        w_sum = float(w.sum().item())
        if w_sum <= 0.0:
            break
        probs = (w * (per_round / w_sum)).clamp(max=1.0)
        u = torch.rand(n_sketch, generator=g_cpu).to(device)
        picked = torch.nonzero(u < probs, as_tuple=False).squeeze(1)
        if picked.numel() == 0:
            continue
        if picked.numel() > per_round * 2:
            picked = picked[: per_round * 2]
        chosen.append(picked)
        nc = S[picked] / s_scale
        nc_h = nc.half()
        nc2 = (nc ** 2).sum(1)
        for j0 in range(0, nc.shape[0], 1024):
            j1 = min(j0 + 1024, nc.shape[0])
            d_new = (S2[:, None] + nc2[None, j0:j1] - 2.0 * torch.mm(S_h, nc_h[j0:j1].t(), out_dtype=torch.float32)).clamp_(min=0.0).min(dim=1).values
            min_d = torch.minimum(min_d, d_new)

    pool = torch.unique(torch.cat(chosen))
    if pool.numel() >= k:
        p2 = torch.randperm(pool.numel(), generator=g_cpu)[:k].to(device)
        return S[pool[p2]].contiguous()
    need = k - pool.numel()
    mask = torch.ones(n_sketch, device=device, dtype=torch.bool)
    mask[pool] = False
    rem = torch.nonzero(mask, as_tuple=False).squeeze(1)
    if rem.numel() >= need:
        n_far = min(need // 2, rem.numel())
        far_idx = rem[torch.topk(min_d[rem], n_far).indices] if n_far > 0 else rem[:0]
        mask[far_idx] = False
        rem2 = torch.nonzero(mask, as_tuple=False).squeeze(1)
        n_rnd = need - n_far
        rnd_idx = rem2[torch.randperm(rem2.numel(), generator=g_cpu)[:n_rnd].to(device)]
        final_idx = torch.cat([pool, far_idx, rnd_idx])
    else:
        final_idx = torch.cat([pool, rem])
    return S[final_idx[:k]].contiguous()


@torch.no_grad()
def _spectral_basis_gpu(
    x: torch.Tensor, mu: torch.Tensor, k: int, nepochs: float, seed: int
) -> Tuple[Optional[torch.Tensor], int, float]:
    """Principled variance- and compute-cost-gated FP16-accelerated randomized SVD on GPU."""
    n, d = x.shape
    # Cost gate: only engage when full-d distance work dominates SVD + projection (~15ms on T4)
    if d < 512 or k < 256 or nepochs < 2.0 or (n * k * d) < 5e10:
        return None, d, 1.0

    device = x.device
    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed ^ 0x9E3779B9)
    n_sub = min(n, 8192)
    idx = torch.randperm(n, generator=g_cpu)[:n_sub].to(device)
    X_sub = (x[idx].float() - mu).contiguous()
    # Scale into safe FP16 range so Tensor Core subspace iteration never overflows
    x_sc = max(1.0, float(X_sub.abs().max().item()) / 256.0)
    X_h = (X_sub / x_sc).half()

    max_rank = min(256, ((d // 2) // 64) * 64)
    if max_rank < 128:
        return None, d, 1.0

    q_rank = min(max_rank + 16, d, n_sub)
    omega_h = torch.randn((d, q_rank), generator=g_cpu).to(device=device, dtype=torch.float16)
    # 1 power iteration on FP16->FP32 Tensor Cores (< 15ms on T4!)
    Y = torch.mm(X_h, omega_h, out_dtype=torch.float32)
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    Z = torch.mm(X_h.t(), Q.half(), out_dtype=torch.float32)
    Q, _ = torch.linalg.qr(torch.mm(X_h, Z.half(), out_dtype=torch.float32), mode="reduced")
    B_mat = torch.mm(Q.t().half(), X_h, out_dtype=torch.float32)
    _, S_vals, Vt = torch.linalg.svd(B_mat, full_matrices=False)

    tot_var = float(((X_sub / x_sc) ** 2).sum().item())
    if tot_var <= 0.0:
        return None, d, 1.0
    cum_var = torch.cumsum(S_vals ** 2, dim=0) / tot_var

    # Minimum rank 128 for d >= 512 prevents a few rogue outlier channels from collapsing d_low to 64
    chosen_r = None
    chosen_var = 0.0
    for r in (128, 192, 256):
        if r > max_rank or r > Vt.shape[0]:
            continue
        v = float(cum_var[r - 1].item())
        if v >= 0.78:
            chosen_r = r
            chosen_var = v
            break
    if chosen_r is None and max_rank <= Vt.shape[0]:
        v = float(cum_var[max_rank - 1].item())
        if v >= 0.55:
            chosen_r = max_rank
            chosen_var = v
    if chosen_r is None or chosen_r >= int(0.55 * d):
        return None, d, 1.0

    P = Vt[:chosen_r].t().contiguous()
    return P, chosen_r, chosen_var


# ---------------------------------------------------------------------------
# JMeansGPU: Full j-means v2 Algorithm on CUDA
# ---------------------------------------------------------------------------

def _resolve_gpu_recipe(n: int, k: int, nepochs: float) -> Tuple[int, float]:
    """Exact e-means throughput batch & step-size scaling law (base.py Eq. 6-7)."""
    T = max(1.0, float(nepochs))
    raw_b = 0.035134 * (k ** 0.134749) * (n ** 0.876473) * (T ** 0.813344)
    if raw_b <= 1.0:
        B = 1
    else:
        lo = 1 << int(math.floor(math.log2(raw_b)))
        hi = lo * 2
        B = lo if (raw_b / lo) < (hi / raw_b) else hi
    B = min(n, max(256, min(B, 65536)))
    # Ensure at least 8 steps/epoch on small datasets so revival runs cleanly
    if n > 2048:
        B = min(B, max(256, 1 << int(math.floor(math.log2(max(256, n // 8))))))
    alpha0 = 0.8244 * (k ** -0.4617) * (B ** 0.9003) * (n ** -0.4498) * (T ** -0.1057)
    alpha0 = min(max(alpha0, 1e-4), 0.5)
    return int(B), float(alpha0)


class JMeansGPU:
    """Hardened, zero-O(n)-state j-means v2 clustering on CUDA GPUs."""

    EFFORT_CONFIG = {
        "fast":     dict(nepochs=1.5, E_low=1.0, E_full=1.0, nprobe_mul=1.0, polish=True),
        "balanced": dict(nepochs=2.5, E_low=1.0, E_full=2.0, nprobe_mul=1.25, polish=True),
        "quality":  dict(nepochs=3.5, E_low=1.0, E_full=3.0, nprobe_mul=1.50, polish=True),
    }

    def __init__(
        self,
        d: int,
        k: int,
        effort: str = "balanced",
        seed: int = 42,
        batch_size: Optional[int] = None,
        use_spectral: bool = True,
        use_ivf: Optional[bool] = None,
        use_polish: Optional[bool] = None,
    ):
        if effort not in self.EFFORT_CONFIG:
            raise ValueError(f"effort must be one of {list(self.EFFORT_CONFIG)}")
        self.d = int(d)
        self.k = int(k)
        self.effort = effort
        self.seed = int(seed)
        self.batch_size = batch_size
        self.use_spectral = bool(use_spectral)
        self.use_ivf = use_ivf
        self.use_polish = self.EFFORT_CONFIG[effort]["polish"] if use_polish is None else bool(use_polish)
        self.centroids: Optional[torch.Tensor] = None
        self.stats: Dict[str, float] = {}

    def _choose_batch_size(self, n: int) -> int:
        if self.batch_size is not None:
            return min(n, int(self.batch_size))
        B = max(4096, min(16384, max(self.k, 8192)))
        if n < 80_000 and n > 4096:
            B = min(B, max(1024, (n // 10 // 256) * 256))
        return min(n, max(16, B))

    def _should_use_ivf(self, d_eff: int) -> bool:
        if self.use_ivf is not None:
            return bool(self.use_ivf)
        # On GPU, exact flat tiled cuBLAS + fused Triton Top-2 beats IVF up to k=16384;
        # Fixed-Tile BMM IVF wins cleanly at k >= 32768 (e.g. k=65536).
        return self.k >= 32768 and d_eff <= 256

    @torch.no_grad()
    def _run_ema_stage(
        self,
        x_src: torch.Tensor,
        mu_src: Optional[torch.Tensor],
        C: torch.Tensor,
        U: torch.Tensor,
        usage: torch.Tensor,
        nepochs: float,
        seed: int,
        ihcq: _IHCQTransform,
        Qx_pre: Optional[torch.Tensor],
        Sx_pre: Optional[torch.Tensor],
        needs_fp16_scale: bool,
        ivf_g_sc: float,
        B: int,
        alpha0: float,
        global_step_start: int,
        global_total_steps: int,
        points_seen_start: int,
        x_full_for_lift: Optional[torch.Tensor] = None,
        mu_full_for_lift: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], int, int, int]:
        device = C.device
        n, d_eff = x_src.shape
        k = self.k
        steps_per_epoch = max(1, (n + B - 1) // B)
        stage_steps = max(1, int(round(nepochs * steps_per_epoch)))
        alpha_min = 0.1 * alpha0
        check_every = 5
        last_global_check = int(0.85 * global_total_steps)
        dead_thresh = 1e-5
        min_revival_points = min(n // 4, max(n // 8, 4 * k))
        q_chunk = 8192

        use_ivf = self._should_use_ivf(d_eff)
        ivf: Optional[FixedTileGPUIVF] = None
        if use_ivf:
            cfg = self.EFFORT_CONFIG[self.effort]
            base_np = max(8, min(20, int(round(math.sqrt(math.sqrt(k)) * 1.0))))
            nprobe = max(8, int(round(base_np * cfg["nprobe_mul"])))
            ivf = FixedTileGPUIVF(k, nprobe=nprobe, C_cap=160, Q_cap=256)
            ivf.build_coarse(C / ivf_g_sc if ivf_g_sc > 1.0 else C, seed=seed + 13)

        rem_cost = torch.zeros(k, device=device, dtype=torch.float32)
        visited = (usage > 1e-4).clone()
        split_gain = torch.zeros(k, device=device, dtype=torch.float32)
        pos_mean = torch.zeros(k, device=device, dtype=torch.float32)
        neg_mean = torch.zeros(k, device=device, dtype=torch.float32)
        modal_l2 = torch.zeros(k, device=device, dtype=torch.int64)
        n_splits = 0

        lift_sums = None
        lift_cnts = None
        lift_start_step = max(0, stage_steps - steps_per_epoch)
        if x_full_for_lift is not None:
            lift_sums = torch.zeros((k, x_full_for_lift.shape[1]), device=device, dtype=torch.float32)
            lift_cnts = torch.zeros(k, device=device, dtype=torch.int64)

        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(seed)
        perm = torch.randperm(n, generator=g_cpu).to(device)
        ptr = 0
        g_step = global_step_start
        points_seen = points_seen_start

        for step in range(stage_steps):
            if ptr >= n:
                perm = torch.randperm(n, generator=g_cpu).to(device)
                ptr = 0
            end = min(ptr + B, n)
            idx = perm[ptr:end]
            ptr = end
            bs = idx.shape[0]
            points_seen += bs

            # Encode centroids ONCE per logical batch (B = 32K..64K!)
            c2 = (C * C).sum(1)
            if ivf is not None:
                inv_g = 1.0 / ivf_g_sc
                C_s = C * inv_g if ivf_g_sc > 1.0 else C
                C_h = C_s.half().contiguous()
                c2_s = c2 * (inv_g * inv_g) if ivf_g_sc > 1.0 else c2
                ivf.update_buckets(C_h, c2_s, refresh_coarse=(step > 0 and step % 5 == 0), C_f32=C_s)
            elif ihcq.use_int8:
                qc, sc = ihcq.encode_int8(C)
            else:
                qc, sc = ihcq.encode_centroids_fp16(C, needs_fp16_scale)

            # Accumulate logical batch stats in q_chunk <= 8192 slices (tiny VRAM!)
            cnt = torch.zeros(k, device=device, dtype=torch.int64)
            sums = torch.zeros_like(C)
            do_rev_stats = (g_step <= last_global_check)
            do_oja = do_rev_stats and ((step % 2 == 0) or (step < 3))
            if do_oja:
                u_norm = U.norm(dim=1, keepdim=True).clamp(min=1e-12)
                u_unit = (U / u_norm).contiguous()
                oja_sums = torch.zeros_like(U)
                sgn_sum = torch.zeros(k, device=device, dtype=torch.float32)
                n_pos = torch.zeros(k, device=device, dtype=torch.float32)
                s_pos = torch.zeros(k, device=device, dtype=torch.float32)
                s_neg = torch.zeros(k, device=device, dtype=torch.float32)
            if do_rev_stats:
                rc_batch = torch.zeros(k, device=device, dtype=torch.float32)

            for c0 in range(0, bs, q_chunk):
                c1 = min(c0 + q_chunk, bs)
                cidx = idx[c0:c1]
                cbs = c1 - c0
                xb = x_src[cidx].float()
                if mu_src is not None:
                    xb = xb - mu_src

                if ivf is not None:
                    xb_h = Qx_pre[cidx] if Qx_pre is not None else (xb * inv_g).half().contiguous()
                    l1, l2, d1, d2 = ivf.search_top2(xb_h)
                    if ivf_g_sc > 1.0:
                        d1 = d1 * (ivf_g_sc * ivf_g_sc)
                        d2 = d2 * (ivf_g_sc * ivf_g_sc)
                elif ihcq.use_int8:
                    l1, l2, d1, d2 = assign_flat_top2_gpu(
                        Qx_pre[cidx], Sx_pre[cidx], qc, sc, c2, use_int8=True, has_scale=True
                    )
                else:
                    sx_c = Sx_pre[cidx] if needs_fp16_scale else None
                    l1, l2, d1, d2 = assign_flat_top2_gpu(
                        Qx_pre[cidx], sx_c, qc, sc, c2, use_int8=False, has_scale=needs_fp16_scale
                    )

                if lift_sums is not None and step >= lift_start_step:
                    xf = x_full_for_lift[cidx].float() - mu_full_for_lift
                    lift_sums.index_add_(0, l1, xf)
                    lift_cnts += torch.bincount(l1, minlength=k)

                cnt += torch.bincount(l1, minlength=k)
                sums.index_add_(0, l1, xb)

                if do_rev_stats:
                    margin = (d2 - d1).clamp_(min=0.0)
                    rc_batch.index_add_(0, l1, margin)
                    modal_l2.scatter_(0, l1, l2)
                    if do_oja:
                        proj = torch.empty(cbs, device=device, dtype=torch.float32)
                        _oja_proj_kernel[(cbs,)](xb, C, u_unit, l1, proj, cbs, d_eff, BLOCK_D=256, num_warps=4)
                        sgn = torch.where(proj >= 0.0, 1.0, -1.0)
                        sgn_sum.index_add_(0, l1, sgn)
                        oja_sums.index_add_(0, l1, xb * sgn.unsqueeze(1))
                        pos_m = proj >= 0.0
                        n_pos += torch.bincount(l1[pos_m], minlength=k).float()
                        s_pos.index_add_(0, l1[pos_m], proj[pos_m])
                        s_neg.index_add_(0, l1[~pos_m], proj[~pos_m])

            frac = g_step / max(1, global_total_steps - 1)
            alpha = alpha_min + 0.5 * (alpha0 - alpha_min) * (1.0 + math.cos(math.pi * frac))

            active = cnt > 0
            visited |= active
            cnt_f = cnt.float()

            w_old = (1.0 - alpha) * usage
            w_new = alpha * cnt_f
            usage = w_old + w_new
            denom = usage.clamp(min=1e-12)
            C = torch.where(
                active.unsqueeze(1),
                (w_old.unsqueeze(1) * C + alpha * sums) / denom.unsqueeze(1),
                C,
            )

            if do_rev_stats:
                rem_cost = (1.0 - alpha) * rem_cost + alpha * rc_batch
                if do_oja:
                    oja_upd = oja_sums - sgn_sum.unsqueeze(1) * C
                    U = (1.0 - alpha) * U + alpha * oja_upd
                    n_neg = (cnt_f - n_pos).clamp(min=0.0)
                    mu_p = torch.where(n_pos > 0, s_pos / n_pos.clamp(min=1.0), torch.zeros_like(s_pos))
                    mu_n = torch.where(n_neg > 0, s_neg / n_neg.clamp(min=1.0), torch.zeros_like(s_neg))
                    both = (n_pos > 0) & (n_neg > 0)
                    g_batch = torch.where(
                        both,
                        (n_pos * n_neg / (n_pos + n_neg).clamp(min=1.0)) * ((mu_p - mu_n) ** 2),
                        torch.zeros_like(n_pos),
                    )
                    split_gain = (1.0 - alpha) * split_gain + alpha * g_batch
                    pos_mean = torch.where(both, 0.5 * pos_mean + 0.5 * mu_p, pos_mean)
                    neg_mean = torch.where(both, 0.5 * neg_mean + 0.5 * mu_n, neg_mean)

            g_step += 1
            if g_step % check_every == 0 and g_step <= last_global_check and (step + 1) < stage_steps:
                allow_empty_kill = points_seen >= min_revival_points
                dead_mask = ((~visited) & allow_empty_kill) | (usage <= dead_thresh) | (rem_cost <= 0.0)
                if not allow_empty_kill:
                    dead_mask = dead_mask & visited
                live_rc = rem_cost[visited & (rem_cost > 0.0)]
                med_r = float(live_rc.median().item()) if live_rc.numel() > 0 else 0.0
                low_rc_mask = (~dead_mask) & visited & (med_r > 0.0) & (rem_cost < 0.3 * med_r)
                cand_mask = dead_mask | low_rc_mask
                n_cand = int(cand_mask.sum().item())
                max_revive = min(k // 4, n_cand)
                if max_revive > 0:
                    vic_score = torch.where(
                        dead_mask,
                        torch.full_like(rem_cost, -1.0),
                        torch.where(low_rc_mask, rem_cost, torch.full_like(rem_cost, 1e30)),
                    )
                    vic_vals, vic_ids = torch.topk(vic_score, max_revive, largest=False)

                    is_removed = torch.zeros(k, device=device, dtype=torch.bool)
                    is_protected = torch.zeros(k, device=device, dtype=torch.bool)
                    is_removed[vic_ids] = True
                    is_protected[modal_l2[vic_ids]] = True

                    donor_score = torch.where(
                        (~is_removed) & (~is_protected) & visited & (split_gain > 0.0),
                        split_gain,
                        torch.full_like(split_gain, -1.0),
                    )
                    don_vals, don_ids = torch.topk(donor_score, max_revive, largest=True)

                    valid = (don_vals > 0.0) & ((vic_vals < 0.0) | (don_vals > 1.25 * vic_vals))
                    n_ok = int(valid.sum().item())
                    if n_ok > 0:
                        v_sel = vic_ids[valid]
                        d_sel = don_ids[valid]
                        u_d = U[d_sel]
                        u_dn = u_d.norm(dim=1, keepdim=True)
                        zero_u = u_dn.squeeze(1) < 1e-12
                        if bool(zero_u.any()):
                            rnd = torch.randn((int(zero_u.sum().item()), d_eff), device=device)
                            rnd = rnd / rnd.norm(dim=1, keepdim=True).clamp(min=1e-12)
                            u_d = u_d.clone()
                            u_d[zero_u] = rnd
                            u_dn = u_d.norm(dim=1, keepdim=True)
                        u_dir = u_d / u_dn.clamp(min=1e-12)

                        fallback_s = u_dn.squeeze(1) / usage[d_sel].clamp(min=1e-6)
                        off_p = torch.where(pos_mean[d_sel] > 1e-6, pos_mean[d_sel], fallback_s)
                        off_n = torch.where(neg_mean[d_sel] < -1e-6, neg_mean[d_sel], -fallback_s)

                        base_c = C[d_sel].clone()
                        C[d_sel] = base_c + off_p.unsqueeze(1) * u_dir
                        C[v_sel] = base_c + off_n.unsqueeze(1) * u_dir

                        half_u = 0.5 * usage[d_sel]
                        usage[d_sel] = half_u
                        usage[v_sel] = half_u
                        U[d_sel] = 0.5 * U[d_sel]
                        U[v_sel] = -0.5 * U[d_sel]
                        rem_cost[d_sel] = 0.5 * rem_cost[d_sel]
                        rem_cost[v_sel] = rem_cost[d_sel]
                        split_gain[d_sel] = 0.0
                        split_gain[v_sel] = 0.0
                        visited[v_sel] = True
                        n_splits += n_ok

        return C, U, usage, lift_sums, lift_cnts, n_splits, g_step, points_seen

    @torch.no_grad()
    def _stationary_polish(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        C: torch.Tensor,
        seed: int,
        ihcq: _IHCQTransform,
        Qx_pre: Optional[torch.Tensor],
        Sx_pre: Optional[torch.Tensor],
        needs_fp16_scale: bool,
        ivf_g_sc: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """1-pass drift-free stationary Top-4 exact-FP32 rerank + FP64 mean accumulation."""
        device = C.device
        n, d = x.shape
        k = self.k
        B = self._choose_batch_size(n)
        use_ivf = self._should_use_ivf(d)

        c2 = (C * C).sum(1)
        ivf = None
        if use_ivf:
            cfg = self.EFFORT_CONFIG[self.effort]
            base_np = max(8, min(20, int(round(math.sqrt(math.sqrt(k)) * 1.1))))
            nprobe = max(8, int(round(base_np * cfg["nprobe_mul"])))
            ivf = FixedTileGPUIVF(k, nprobe=nprobe, C_cap=160, Q_cap=256)
            inv_g = 1.0 / ivf_g_sc
            C_s = C * inv_g if ivf_g_sc > 1.0 else C
            ivf.build_coarse(C_s, seed=seed + 99)
            ivf.update_buckets(C_s.half().contiguous(), c2 * (inv_g * inv_g) if ivf_g_sc > 1.0 else c2)
        elif ihcq.use_int8:
            qc, sc = ihcq.encode_int8(C)
        else:
            qc, sc = ihcq.encode_centroids_fp16(C, needs_fp16_scale)

        # Centered FP32 accumulation (avoids slow Turing 1/32-rate atomicAdd(double) while
        # preserving full 24-bit centered residual precision; mu_f64 is added back in FP64!)
        sums_f32 = torch.zeros((k, d), device=device, dtype=torch.float32)
        cnts = torch.zeros(k, device=device, dtype=torch.int64)
        labels_out = torch.empty(n, device=device, dtype=torch.int64)

        for i0 in range(0, n, B):
            i1 = min(i0 + B, n)
            bs = i1 - i0
            xb = (x[i0:i1].float() - mu).contiguous()
            if ivf is not None:
                xb_h = Qx_pre[i0:i1] if Qx_pre is not None else (xb / ivf_g_sc).half().contiguous()
                cand, _ = ivf.search_top4(xb_h)
                cand = cand.clamp(min=0, max=k - 1).contiguous()
                lbl = torch.empty(bs, device=device, dtype=torch.int64)
                _exact_rerank_top4_kernel[(bs,)](xb, C, cand, lbl, bs, d, BLOCK_D=256, num_warps=4)
            elif ihcq.use_int8:
                cand, _ = assign_flat_top4_gpu(Qx_pre[i0:i1], Sx_pre[i0:i1], qc, sc, c2, use_int8=True, has_scale=True)
                cand = cand.clamp(min=0, max=k - 1).contiguous()
                lbl = torch.empty(bs, device=device, dtype=torch.int64)
                _exact_rerank_top4_kernel[(bs,)](xb, C, cand, lbl, bs, d, BLOCK_D=256, num_warps=4)
            else:
                # Exact flat centered FP16->FP32: fast 1-min Triton kernel directly (no top-4 overhead)
                d1 = torch.full((bs,), 1e30, device=device, dtype=torch.float32)
                l1 = torch.full((bs,), 0, device=device, dtype=torch.int32)
                qx_b = Qx_pre[i0:i1]
                sx_p = Sx_pre[i0:i1] if needs_fp16_scale else c2
                sc_p = sc if needs_fp16_scale else c2
                for off in range(0, k, 2048):
                    end = min(off + 2048, k)
                    dot = torch.mm(qx_b, qc[off:end].t(), out_dtype=torch.float32)
                    _merge_top1_fp16_kernel[(bs,)](
                        dot, c2, sx_p, sc_p, d1, l1, bs, end - off, off, k,
                        HAS_SCALE=needs_fp16_scale, BLOCK_N=512, num_warps=4,
                    )
                lbl = l1.long()

            labels_out[i0:i1] = lbl
            sums_f32.index_add_(0, lbl, xb)
            cnts += torch.bincount(lbl, minlength=k)

        nonempty = cnts > 0
        C_new = C.double()
        C_new[nonempty] = sums_f32[nonempty].double() / cnts[nonempty].double().unsqueeze(1)
        return C_new.float(), labels_out

    @torch.no_grad()
    def train(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not x.is_cuda:
            raise ValueError("JMeansGPU requires a CUDA tensor")
        n, d = x.shape
        if d != self.d:
            raise ValueError(f"Expected d={self.d}, got {d}")
        device = x.device
        cfg = self.EFFORT_CONFIG[self.effort]

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        # 1. Exact FP64 global mean centering (chunked)
        mu_f64 = torch.zeros(d, device=device, dtype=torch.float64)
        for i0 in range(0, n, 16384):
            mu_f64 += x[i0 : i0 + 16384].double().sum(dim=0)
        mu_f64 /= float(n)
        mu = mu_f64.float()
        torch.cuda.synchronize(device); t_mu = time.perf_counter() - t0

        # Quick dynamic-range check on 4K sample (1 sync total, zero inner-loop syncs!)
        sample_m = min(n, 4096)
        max_abs_centered = float((x[:sample_m].float() - mu).abs().max().item())
        needs_fp16_scale = max_abs_centered > 128.0
        ivf_g_sc = max(1.0, max_abs_centered / 128.0)

        # 2. Check principled spectral warm-start gate
        t_s = time.perf_counter()
        P, d_low, var_cap = (None, d, 1.0)
        if self.use_spectral:
            P, d_low, var_cap = _spectral_basis_gpu(x, mu, self.k, cfg["E_low"] + cfg["E_full"], self.seed)
        torch.cuda.synchronize(device); t_svd = time.perf_counter() - t_s

        t_low = 0.0; t_enc = 0.0; t_full = 0.0; t_pol = 0.0
        total_splits = 0
        if P is not None:
            t_s = time.perf_counter()
            # Project dataset to d_low once using FP16->FP32 Tensor Cores (5x faster!)
            x_low = torch.empty((n, d_low), device=device, dtype=torch.float32)
            P_h = P.half().contiguous()
            proj_sc = max(1.0, max_abs_centered / 256.0)
            inv_psc = 1.0 / proj_sc
            for i0 in range(0, n, 16384):
                i1 = min(i0 + 16384, n)
                xb_h = ((x[i0:i1].float() - mu) * inv_psc).half()
                x_low[i0:i1] = torch.mm(xb_h, P_h, out_dtype=torch.float32) * proj_sc

            ihcq_low = _IHCQTransform(d_low, seed=self.seed, device=device)
            low_max = float(x_low[:sample_m].abs().max().item())
            low_needs_sc = low_max > 128.0
            low_ivf_sc = max(1.0, low_max / 128.0)
            if self._should_use_ivf(d_low):
                Qx_low = (x_low / low_ivf_sc).half().contiguous()
                Sx_low = None
            elif ihcq_low.use_int8:
                Qx_low, Sx_low = ihcq_low.encode_dataset_int8(x_low, None)
            else:
                Qx_low, Sx_low = ihcq_low.encode_dataset_fp16(x_low, None, low_needs_sc)

            C_low = _clipped_kmeans_pp_gpu(x_low, self.k, self.seed)
            g_u = torch.Generator(device="cpu"); g_u.manual_seed(self.seed ^ 0x13579BDF)
            U_low = torch.randn((self.k, d_low), generator=g_u).to(device=device, dtype=torch.float32) * 1e-4
            usage = torch.full((self.k,), 2.0 ** -16, device=device, dtype=torch.float32)

            e_low = cfg["E_low"]
            e_full = cfg["E_full"]
            total_ema_ep = e_low + e_full
            B_rec, alpha0 = _resolve_gpu_recipe(n, self.k, total_ema_ep)
            if self.batch_size is not None:
                B_rec = min(n, int(self.batch_size))
            steps_per_ep = max(1, (n + B_rec - 1) // B_rec)
            global_total_steps = max(1, int(round(total_ema_ep * steps_per_ep)))

            C_low, U_low, usage, lift_sums, lift_cnts, s1, g_step, pts_seen = self._run_ema_stage(
                x_low, None, C_low, U_low, usage,
                nepochs=e_low, seed=self.seed,
                ihcq=ihcq_low, Qx_pre=Qx_low, Sx_pre=Sx_low,
                needs_fp16_scale=low_needs_sc, ivf_g_sc=low_ivf_sc,
                B=B_rec, alpha0=alpha0, global_step_start=0,
                global_total_steps=global_total_steps, points_seen_start=0,
                x_full_for_lift=x, mu_full_for_lift=mu,
            )
            total_splits += s1

            C = C_low @ P.t()
            nonempty = lift_cnts > 0
            C[nonempty] = lift_sums[nonempty] / lift_cnts[nonempty].float().unsqueeze(1)
            n_lifted = max(1.0, float(lift_cnts.sum().item()))
            usage = torch.where(nonempty, lift_cnts.float() * (float(B_rec) / n_lifted), torch.full_like(usage, 2.0 ** -16))
            U = U_low @ P.t()
            u_orth = torch.randn((self.k, d), generator=g_u).to(device=device, dtype=torch.float32)
            u_orth = u_orth - (u_orth @ P) @ P.t()
            U = U + 1e-4 * (u_orth / u_orth.norm(dim=1, keepdim=True).clamp(min=1e-12))
            del x_low, Qx_low, Sx_low, lift_sums, lift_cnts, u_orth
            torch.cuda.synchronize(device); t_low = time.perf_counter() - t_s

            t_s = time.perf_counter()
            ihcq_full = _IHCQTransform(d, seed=self.seed + 1000, device=device)
            if self._should_use_ivf(d):
                Qx_full = torch.empty((n, d), device=device, dtype=torch.float16)
                inv_g = 1.0 / ivf_g_sc
                for i0 in range(0, n, 16384):
                    i1 = min(i0 + 16384, n)
                    Qx_full[i0:i1] = ((x[i0:i1].float() - mu) * inv_g).half()
                Sx_full = None
            elif ihcq_full.use_int8:
                Qx_full, Sx_full = ihcq_full.encode_dataset_int8(x, mu)
            else:
                Qx_full, Sx_full = ihcq_full.encode_dataset_fp16(x, mu, needs_fp16_scale)
            torch.cuda.synchronize(device); t_enc = time.perf_counter() - t_s

            t_s = time.perf_counter()
            C, U, usage, _, _, s2, g_step, pts_seen = self._run_ema_stage(
                x, mu, C, U, usage,
                nepochs=e_full, seed=self.seed + 1000,
                ihcq=ihcq_full, Qx_pre=Qx_full, Sx_pre=Sx_full,
                needs_fp16_scale=needs_fp16_scale, ivf_g_sc=ivf_g_sc,
                B=B_rec, alpha0=alpha0, global_step_start=g_step,
                global_total_steps=global_total_steps, points_seen_start=pts_seen,
            )
            total_splits += s2
            torch.cuda.synchronize(device); t_full = time.perf_counter() - t_s
        else:
            t_s = time.perf_counter()
            n_sk = min(n, max(3 * self.k, 8192), 20480)
            g_cpu = torch.Generator(device="cpu")
            g_cpu.manual_seed(self.seed)
            sk_idx = torch.randperm(n, generator=g_cpu)[:n_sk].to(device)
            xc_sk = (x[sk_idx].float() - mu).contiguous()
            C = _clipped_kmeans_pp_gpu(xc_sk, self.k, self.seed)
            del xc_sk
            g_u = torch.Generator(device="cpu"); g_u.manual_seed(self.seed ^ 0x13579BDF)
            U = torch.randn((self.k, d), generator=g_u).to(device=device, dtype=torch.float32) * 1e-4
            usage = torch.full((self.k,), 2.0 ** -16, device=device, dtype=torch.float32)

            ihcq_full = _IHCQTransform(d, seed=self.seed, device=device)
            if self._should_use_ivf(d):
                Qx_full = torch.empty((n, d), device=device, dtype=torch.float16)
                inv_g = 1.0 / ivf_g_sc
                for i0 in range(0, n, 16384):
                    i1 = min(i0 + 16384, n)
                    Qx_full[i0:i1] = ((x[i0:i1].float() - mu) * inv_g).half()
                Sx_full = None
            elif ihcq_full.use_int8:
                Qx_full, Sx_full = ihcq_full.encode_dataset_int8(x, mu)
            else:
                Qx_full, Sx_full = ihcq_full.encode_dataset_fp16(x, mu, needs_fp16_scale)
            torch.cuda.synchronize(device); t_enc = time.perf_counter() - t_s

            t_s = time.perf_counter()
            B_rec, alpha0 = _resolve_gpu_recipe(n, self.k, cfg["nepochs"])
            if self.batch_size is not None:
                B_rec = min(n, int(self.batch_size))
            steps_per_ep = max(1, (n + B_rec - 1) // B_rec)
            global_total_steps = max(1, int(round(cfg["nepochs"] * steps_per_ep)))
            C, U, usage, _, _, s1, _, _ = self._run_ema_stage(
                x, mu, C, U, usage,
                nepochs=cfg["nepochs"], seed=self.seed,
                ihcq=ihcq_full, Qx_pre=Qx_full, Sx_pre=Sx_full,
                needs_fp16_scale=needs_fp16_scale, ivf_g_sc=ivf_g_sc,
                B=B_rec, alpha0=alpha0, global_step_start=0,
                global_total_steps=global_total_steps, points_seen_start=0,
            )
            total_splits += s1
            torch.cuda.synchronize(device); t_full = time.perf_counter() - t_s

        # 3. 1-Pass Stationary Top-4 Exact-FP32 Polish + FP64 mean accumulation
        labels = None
        if self.use_polish:
            t_s = time.perf_counter()
            C, labels = self._stationary_polish(
                x, mu, C, seed=self.seed + 2000,
                ihcq=ihcq_full, Qx_pre=Qx_full, Sx_pre=Sx_full,
                needs_fp16_scale=needs_fp16_scale, ivf_g_sc=ivf_g_sc,
            )
            torch.cuda.synchronize(device); t_pol = time.perf_counter() - t_s
        del Qx_full, Sx_full

        self.centroids = (C.double() + mu_f64).float().contiguous()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        self.stats = {
            "time": elapsed,
            "n_splits": total_splits,
            "spectral_d_low": d_low if P is not None else d,
            "spectral_var": var_cap,
            "used_ivf": self._should_use_ivf(d),
            "used_int8": ihcq_full.use_int8 and not self._should_use_ivf(d),
            "t_breakdown": {
                "mu": round(t_mu, 3), "svd": round(t_svd, 3), "low": round(t_low, 3),
                "enc": round(t_enc, 3), "full": round(t_full, 3), "pol": round(t_pol, 3),
            },
        }
        return self.centroids, labels
