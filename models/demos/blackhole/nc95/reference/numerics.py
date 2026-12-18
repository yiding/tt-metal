# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Number formats used by the nc95 oracle and the N1 precision arms (pure torch, CPU).

- MXFP4 (checkpoint experts): uint8 bytes, low nibble = even column, E2M1 codes; one E8M0 scale per 32
  columns (along K, the input dim of the [out, in] weight).
- MXFP8 (official serving trunk): e4m3 values with a power-of-two scale per 32 along K. Weight scales come
  from `qscale_weight`; dynamic activation scales are 2^ceil(log2(amax/448)) (wide_residual.py
  `_rms_norm_store`, indexer.py `_ue8m0_scale_from_amax`).
- bfp8_b / bfp4_b (Blackhole block float, host packer semantics): 16-element blocks along the tensor's last
  dim, shared exponent = floor(log2(max|x|)) of the block, sign-magnitude mantissa of 7 / 3 bits (incl. the
  hidden bit), round to nearest with ties to even, saturating at the max mantissa (tt_metal
  impl/data_format/blockfloat_common.cpp convert_u32_to_bfp). Verified bit-equal to ttnn.from_torch /
  to_torch in tools/n1_xcheck.py (run under the simulator).
"""

import torch

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


_PAIR = torch.stack([E2M1[torch.arange(256) & 15], E2M1[torch.arange(256) >> 4]], dim=-1)  # byte -> (even, odd)
_POW2 = torch.exp2(torch.arange(256, dtype=torch.float32) - 127.0)  # E8M0 byte -> scale


def mxfp4_dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[N, K/2] uint8 + [N, K/32] uint8 E8M0 -> exact fp32 [N, K] (low nibble = even column)."""
    n = w.shape[0]
    q = torch.nn.functional.embedding(w.reshape(-1).to(torch.int32), _PAIR).view(n, -1, 32)
    return (q * _POW2[scale.reshape(-1).to(torch.int32)].view(n, -1, 1)).reshape(n, -1)


def bfp_round(x: torch.Tensor, mbits: int) -> torch.Tensor:
    """Block-float rounding along the last dim (16-blocks). mbits=7 -> bfp8_b, 3 -> bfp4_b."""
    shape = x.shape
    s = x.float().reshape(*shape[:-1], -1, 16)
    a = s.abs().amax(-1, keepdim=True)
    e = torch.floor(torch.log2(torch.where(a > 0, a, torch.ones_like(a))))
    step = torch.exp2(e - (mbits - 1))
    m = torch.clamp(torch.round(s.abs() / step), 0, 2**mbits - 1)  # torch.round = half to even
    return (torch.sign(s) * m * step).reshape(shape)


def pow2_ceil_scale(amax: torch.Tensor, fmax: float = 448.0) -> torch.Tensor:
    """Power-of-two scale >= amax/fmax (UE8M0 'round up'); 0 for an all-zero block.

    As the reference's bit trick `(bits(scale) + 0x7FFFFF) & 0x7F800000` (indexer.py `_ue8m0_scale_from_amax`), a
    denormal scale rounds up to 2^-126, so 1/scale stays finite (no 0 * inf = NaN on tiny blocks)."""
    sc = amax.float() / fmax
    e = torch.ceil(torch.log2(torch.where(sc > 0, sc, torch.ones_like(sc)))).clamp_min(-126.0)
    out = torch.exp2(e)
    return torch.where(sc > 0, out, torch.zeros_like(out))


def fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even onto e4m3fn, saturating at 448."""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def mxfp8_act(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Dynamic MXFP8 fake-quant along the last dim (blocks of 32), as the serving kernels do."""
    shape = x.shape
    s = x.float().reshape(*shape[:-1], -1, block)
    sc = pow2_ceil_scale(s.abs().amax(-1, keepdim=True))
    inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    return (fp8_e4m3(s * inv) * sc).reshape(shape)


def fp8_rowwise(x: torch.Tensor, block: int, amax_floor: float = 0.0) -> torch.Tensor:
    """fp8 e4m3 fake-quant with a power-of-two scale per `block` along the last dim (indexer q/k, fp8 KV)."""
    shape = x.shape
    s = x.float().reshape(*shape[:-1], -1, block)
    amax = s.abs().amax(-1, keepdim=True).clamp_min(amax_floor)
    sc = pow2_ceil_scale(amax)
    inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
    return (fp8_e4m3(s * inv) * sc).reshape(shape), sc.reshape(*shape[:-1], -1)


def mxfp8_weight(w_bf16: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """model.py quantize_weight_to_mxfp8 + dequant: e4m3(W / scale) * scale with the checkpoint's scales."""
    m, n = qscale.shape
    W = w_bf16.float().view(m, w_bf16.shape[0] // m, n, w_bf16.shape[1] // n)
    sc = qscale.float().view(m, 1, n, 1)
    return (fp8_e4m3(W / sc) * sc).reshape(w_bf16.shape)


def bf16r(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()
