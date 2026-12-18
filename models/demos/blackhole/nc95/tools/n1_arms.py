# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N1 expert-precision arms (CPU emulation). See the note `2026-12-18 - nc95 n1 expert precision`.

bfp axis: Blackhole bfp blocks share an exponent over 16 consecutive elements of a tile row, i.e. along the last
dim of the tensor handed to ttnn.from_torch. moe_compute packs expert weights as in1 = W^T [K, N] (q38fn
bf4_pack.py), so on device the blocks run along N (the output dim). "N" arms emulate that; "K" arms are the
alternative orientation (blocks inside one MXFP4 scale group; bfp8 is then exact).
"""

from models.demos.blackhole.nc95.reference.model import Precision

ARMS = {
    # reference
    "oracle": Precision(name="oracle"),
    # floors: fp32 accumulate order (chunked teacher forcing) and bf16 activations at the reference's rounding points
    "floor_order": Precision(name="floor_order", extra={"tf_chunk": 512}),
    "floor_bf16act": Precision(name="floor_bf16act", act_bf16=True),
    # official serving emulation: MXFP8 trunk (qscale'd weights) + MXFP8 dynamic activations into MXFP8 / MXFP4
    # GEMMs + fp8 indexer q/k + fp8 KV (trunk DSA), bf16 activations, exact MXFP4 experts, bf16 LM head
    "serving": Precision(name="serving", dense="mxfp8", act_bf16=True, act_fp8=True, idx_fp8=True, kv_fp8=True),
    # device emulation: bfp8_b dense + LM head, bf16 activations; experts bfp8_b / bfp4_b (trunk and MTP)
    "dev_bf8": Precision(name="dev_bf8", dense="bfp8", experts="bfp8", expert_axis="N", act_bf16=True, lm_head="bfp8"),
    "dev_bf4": Precision(name="dev_bf4", dense="bfp8", experts="bfp4", expert_axis="N", act_bf16=True, lm_head="bfp8"),
    "dev_bf8_k": Precision(
        name="dev_bf8_k", dense="bfp8", experts="bfp8", expert_axis="K", act_bf16=True, lm_head="bfp8"
    ),
    "dev_bf4_k": Precision(
        name="dev_bf4_k", dense="bfp8", experts="bfp4", expert_axis="K", act_bf16=True, lm_head="bfp8"
    ),
    # isolation: exact trunk, only the experts at bfp4 (N)
    "exp_bf4_only": Precision(name="exp_bf4_only", experts="bfp4", expert_axis="N"),
}
