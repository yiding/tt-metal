# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5a diagnostic: precision of FPU ops on fp32 operands (HiFi4, fp32 DST). One core, one tile each.
out0 = a @ b; out1 = c + a @ b (c copied exactly into DST first); out2 = a * b (eltwise FPU); out3 = transpose(a).
Reports the effective mantissa bits each operand keeps."""

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def bits_kept(got, exact):
    """mantissa bits matching: -log2(max relative error)"""
    rel = ((got.double() - exact.double()).abs() / exact.double().abs().clamp_min(1e-30)).max()
    return float(-torch.log2(rel.clamp_min(2.0**-30)))


def main():
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    K = "models/demos/blackhole/nc95/tt/fused/probe/kernels"
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])

    def dev(x):
        return ttnn.from_torch(x.reshape(1, 1, 32, 32).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def run(a, b, c):
        A, B, C = dev(a), dev(b), dev(c)
        O = fp.allocate([1, 1, 224, 32], ttnn.float32, ttnn.TILE_LAYOUT, mesh)
        rd = fp.reader_kernel(f"{K}/reader.cpp", crs, fp.accessor_args(A) + fp.accessor_args(B) + fp.accessor_args(C),
                              [(core, [A.buffer_address(), B.buffer_address(), C.buffer_address()])])
        wr = fp.writer_kernel(f"{K}/writer.cpp", crs, [7] + fp.accessor_args(O), [(core, [O.buffer_address()])])
        cp = fp.compute_kernel(f"{K}/compute.cpp", crs, [], [], fp32_dest=True, unpack_to_dest_fp32=(2,))
        cbs = [fp.cb_descriptor(i, ttnn.float32, 4096, n, crs) for i, n in ((0, 1), (1, 1), (2, 1), (3, 1), (16, 7))]
        fp.run_program([A, B, C, O], fp.program_descriptor([rd, wr, cp], cbs))
        return ttnn.to_torch(O).float().reshape(7, 32, 32)

    g = torch.Generator().manual_seed(0)
    x = 1 + torch.rand(32, 32, generator=g)  # [1, 2): exponent fixed, mantissa random
    eye = torch.eye(32)
    try:
        o = run(x, eye, torch.zeros(32, 32))
        print("a operand (in0) via matmul a@I:", bits_kept(o[0], x))
        print("eltwise a*I diag:", bits_kept(torch.diagonal(o[2]), torch.diagonal(x)))
        print("transpose(a):", bits_kept(o[3], x.t()))
        o = run(eye, x, torch.zeros(32, 32))
        print("b operand (in1) via matmul I@b:", bits_kept(o[0], x))
        # exact products: a, b with 9 explicit bits; accumulate onto c
        def tr(v, bits):
            i = v.view(torch.int32)
            return (i & ~((1 << (23 - bits)) - 1)).view(torch.float32)
        for nb in (7, 8, 9, 10):
            a9, b9 = tr(x.clone(), nb), tr((1 + torch.rand(32, 32, generator=g)), nb)
            o = run(a9, b9, torch.zeros(32, 32))
            print(f"{nb}-bit operands: a@b bits", bits_kept(o[0], (a9.double() @ b9.double()).float()))
        a9, b9 = tr(x.clone(), 7) * 1e-3, tr(1 + torch.rand(32, 32, generator=g), 7)
        c = 1 + torch.rand(32, 32, generator=g)
        o = run(a9, b9, c)
        ex = (c.double() + a9.double() @ b9.double())
        print("c + small a@b (bf16-exact operands): bits", bits_kept(o[1], ex.float()), " vs c only", bits_kept(c, ex.float()))
        a9 = tr(1 + torch.rand(32, 32, generator=g), 9)
        b9 = tr(1 + torch.rand(32, 32, generator=g), 9)
        c9 = tr(1 + torch.rand(32, 32, generator=g), 9) * 2.0**-9
        o = run(a9, b9, c9)
        ex = a9.double() @ b9.double() + c9.double() @ b9.double()
        print("a@b + small c@b (two matmul calls, 9-bit operands): bits", bits_kept(o[4], ex.float()),
              " vs a@b only", bits_kept((a9.double() @ b9.double()).float(), ex.float()))
        c9 = tr(1 + torch.rand(32, 32, generator=g), 9)
        o = run(a9, b9, c9)
        ex = a9.double() @ b9.double() + c9.double() @ b9.double()
        print("a@b + c@b (same size): bits", bits_kept(o[4], ex.float()))
        v = 0.3 + torch.rand(32, 32, generator=g)
        vh = tr(v.clone(), 9)
        vl = v - vh
        o = run(torch.ones(32, 32), vh, vl)
        ex = v[:, :1].expand(32, 32)
        print("1*bcast_cols(hi) + 1*bcast_cols(lo): bits", bits_kept(o[5], ex), " hi only", bits_kept(vh[:, :1].expand(32, 32), ex))
        sq = torch.rand(32, 32, generator=g)
        sh = tr(sq.clone(), 9)
        o = run(sh, torch.ones(32, 32), sq - sh)
        ex = sq.double().sum(1).float()
        print("reduce rows hi + lo: bits", bits_kept(o[6][:, 0], ex), " hi only exact sum bits", bits_kept(sh.double().sum(1).float(), ex))
        # row sums of squares of normal values (spread exponents) via ones-matmul, hi + lo (row_stat)
        for scale in (1.0, 0.3):
            xs = torch.randn(32, 32, generator=g) * scale
            sq = xs * xs
            sh = tr(sq.clone(), 9)
            o = run(sh, torch.ones(32, 32), sq - sh)
            ex = sq.double().sum(1)
            print(f"ones-matmul row sums (randn*{scale})^2: hi+lo rel err max", float(((o[4][:, 0].double() - ex) / ex).abs().max()),
                  " hi only call rel max", float(((o[0][:, 0].double() - sh.double().sum(1)) / ex).abs().max()),
                  " mean signed", float(((o[4][:, 0].double() - ex) / ex).mean()))
        small = tr(x.clone(), 7) * 2.0**-12
        o = run(small, eye, torch.zeros(32, 32))
        print("small a@I bits", bits_kept(o[0], small))
    finally:
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
