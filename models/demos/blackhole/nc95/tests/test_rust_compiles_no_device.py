# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every kernel in Rust compiles with the toolchain folder that the launcher names. rustc does it for this computer, as before each first launch
(ttnn_rust.kernel): types, names and constants, all of the kernel, not its machine code. The other tests have a made-up library, so without this one a
folder with another library can break a kernel and nobody sees it before the model opens. Under a second for each."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

NC95 = Path(__file__).resolve().parents[1]
FOLDER = Path(re.search(r"TT_METAL_RUST_TOOLCHAIN:-([^}]+)\}", (NC95 / "tools" / "nc95_vllm_serve.sh").read_text())[1])

# Constants as the server has them; resid's step in each of its forms
KERNELS = [
    ("tools/kernels/rows_count.rs", "TOKENS=0"),
    ("tools/kernels/rows_fill.rs", "WORD=2143289344 TOKENS=1"),
    ("tools/kernels/rows_leak.rs", "TOKENS=0"),
    ("tt/fused/ar_rows/kernels/unshard.rs", ""),
    ("tt/fused/dsa_glue/kernels/o_unpack.rs", ""),
    ("tt/fused/dsa_glue/kernels/q_pack.rs", ""),
    ("tt/fused/dsa_select/kernels/deal_check.rs", "LANES=1 ROWS=3 CORES=109 CHUNKS=128"),
    ("tt/fused/dsa_select/kernels/dealer.rs", "LANES=1 ROWS=1 CORES=109 CHUNKS=128"),
    ("tt/fused/dsa_select/kernels/score.rs", "WIDTH=262144 TABLE=128"),
    ("tt/fused/dsa_select/kernels/select.rs", "LANES=1 ROWS=1 CHUNKS=128 WIDTH=262144 TABLE=128"),
    ("tt/fused/experts_idx/kernels/experts_idx.rs", "ROWS=3 FORM=2 CLAMP=1098907648 WEIGHT_BITS=4"),
    ("tt/fused/experts_idx/kernels/experts_idx.rs", "ROWS=3 FORM=2 CLAMP=1098907648 WEIGHT_BITS=8"),
    ("tt/fused/gdp_commit/kernels/commit.rs", "STATES=32"),
    ("tt/fused/gdp_prefill/kernels/post.rs", "HEADS=12 WIDTH=288 Z=264"),
    ("tt/fused/gdp_prefill/kernels/pre.rs", "HEADS=12 WIDTH=288"),
    ("tt/fused/gdp_step/kernels/step.rs", "ROWS=3 LANES=1 HEADS=12 LOGITS=2 VERIFY=1 FOLD=1 SHARD=1"),
    ("tt/fused/head_argmax/kernels/argmax.rs", "ROWS=3 CORES=110"),
    ("tt/fused/head_sample/kernels/residual.rs", "LANES=1 ROWS=3 CARDS=2 COLUMNS=131072 CORES=64"),
    ("tt/fused/head_sample/kernels/rows.rs", "LANES=1 ROWS=1 DRAFTS=1 CARDS=2 COLUMNS=131072 CORES=64 PROBES=0 CHAINS=0 KEEPS=0"),
    ("tt/fused/kv_rows/kernels/copy_rows.rs", "WIDTH=512 PAIRS=24"),
    ("tt/fused/kv_write/kernels/chunk_rows.rs", "TABLE=16"),
    ("tt/fused/kv_write/kernels/keep_front.rs", "TABLE=16"),
    ("tt/fused/kv_write/kernels/rows.rs", "TABLE=16"),
    ("tt/fused/kv_write/kernels/tile_rows.rs", "TABLE=16"),
    ("tt/fused/line_gather/kernels/send_rows.rs", ""),
    ("tt/fused/line_gather/kernels/spin.rs", ""),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=2 GROUP=2 COLUMNS=16 WIDTH=4 WEIGHT_BITS=8 OUT_BITS=32 AHEAD=3 HOLD=3 WHOLE=0 SPREAD=0 OUTS=1 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=2 GROUP=2 COLUMNS=16 WIDTH=4 WEIGHT_BITS=4 OUT_BITS=32 AHEAD=3 HOLD=3 WHOLE=0 SPREAD=0 OUTS=1 FIDELITY=3"),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=6 GROUP=2 COLUMNS=6 WIDTH=3 WEIGHT_BITS=8 OUT_BITS=16 AHEAD=3 HOLD=3 WHOLE=0 SPREAD=0 OUTS=1 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=12 GROUP=6 COLUMNS=1 WIDTH=1 WEIGHT_BITS=16 OUT_BITS=16 AHEAD=3 HOLD=3 WHOLE=0 SPREAD=0 OUTS=1 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=12 GROUP=6 COLUMNS=1 WIDTH=1 WEIGHT_BITS=16 OUT_BITS=32 AHEAD=3 HOLD=8 WHOLE=1 SPREAD=0 OUTS=1 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=12 GROUP=4 COLUMNS=2 WIDTH=2 WEIGHT_BITS=8 OUT_BITS=16 AHEAD=3 HOLD=8 WHOLE=1 SPREAD=0 OUTS=4 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear.rs", "ROWS=12 GROUP=6 COLUMNS=1 WIDTH=1 WEIGHT_BITS=16 OUT_BITS=16 AHEAD=3 HOLD=8 WHOLE=1 SPREAD=1 OUTS=1 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear_go.rs", "ROWS=6 GROUP=2 COLUMNS=6 WIDTH=3 WEIGHT_BITS=8 OUT_BITS=16 AHEAD=1 HOLD=8 WHOLE=0 SPREAD=0 OUTS=1 FIDELITY=4"),
    ("tt/fused/linears/kernels/linear_go.rs", "ROWS=12 GROUP=6 COLUMNS=1 WIDTH=1 WEIGHT_BITS=16 OUT_BITS=16 AHEAD=1 HOLD=8 WHOLE=0 SPREAD=0 OUTS=1 FIDELITY=4"),
    ("tt/fused/logit_mask/kernels/mask.rs", "ROWS=3 CORES=64 TILES=64"),
    ("tt/fused/logit_mask/kernels/store.rs", "PAGES=8"),
    ("tt/fused/moe_grouped/kernels/combine.rs", "HOST=0"),
    ("tt/fused/moe_grouped/kernels/combine.rs", "HOST=1"),
    ("tt/fused/moe_grouped/kernels/count.rs", "BYTES=4 CACHE=0"),
    ("tt/fused/moe_grouped/kernels/count.rs", "BYTES=4 CACHE=1"),
    ("tt/fused/moe_grouped/kernels/expert.rs", ""),
    ("tt/fused/moe_grouped/kernels/gemm.rs", "WEIGHT_BITS=4 CACHE=0"),
    ("tt/fused/moe_grouped/kernels/gemm.rs", "WEIGHT_BITS=4 CACHE=1"),
    ("tt/fused/moe_grouped/kernels/gemm.rs", "WEIGHT_BITS=8 CACHE=0"),
    ("tt/fused/moe_grouped/kernels/gemm.rs", "WEIGHT_BITS=8 CACHE=1"),
    ("tt/fused/moe_grouped/kernels/map.rs", ""),
    ("tt/fused/moe_route/kernels/rows.rs", "ROWS=3 SCALE=1078607217 REMAP=0 LAT=1 RECORD=8 TABLE=32"),
    ("tt/fused/moe_route/kernels/rows.rs", "ROWS=3 SCALE=1078607217 REMAP=1 LAT=24 RECORD=1216 TABLE=512"),
    ("tt/fused/moe_route/kernels/rows.rs", "ROWS=3 SCALE=1078607217 REMAP=2 LAT=24 RECORD=8 TABLE=512"),
    ("tt/fused/moe_route/kernels/tiles.rs", "ROWS=1 LINES=1"),
    ("tt/fused/page_rows/kernels/translate.rs", "TABLE=128"),
    ("tt/fused/relu2/kernels/relu2.rs", "SHARD=1"),
    ("tt/fused/resid/kernels/ln.rs", "K=3 FOURS=1 SHARD=0"),
    ("tt/fused/resid/kernels/rows.rs", "NS=3 WRITE=1 YP=2 READS=1 DT=96 LAST=32"),
    ("tt/fused/resid/kernels/step.rs", "K=3 NS=3 SP=1 YP=2 WRITE=1 FOLD=0 KEEP=0 Z=0 READS=1 FOURS=1 LINES=2 SHARD=0 SIZE=3072"),
    ("tt/fused/resid/kernels/step.rs", "K=3 NS=3 SP=1 YP=2 WRITE=1 FOLD=0 KEEP=0 Z=1 READS=2 FOURS=1 LINES=2 SHARD=0 SIZE=3072"),
    ("tt/fused/resid/kernels/step.rs", "K=1 NS=1 SP=2 YP=1 WRITE=0 FOLD=0 KEEP=0 Z=0 READS=1 FOURS=1 LINES=1 SHARD=0 SIZE=768"),
    ("tt/fused/resid/kernels/step.rs", "K=3 NS=1 SP=2 YP=1 WRITE=0 FOLD=1 KEEP=1 Z=1 READS=1 FOURS=1 LINES=4 SHARD=0 SIZE=3072"),
    ("tt/fused/resid/kernels/step.rs", "K=3 NS=1 SP=1 YP=1 WRITE=0 FOLD=0 KEEP=0 Z=0 READS=1 FOURS=1 LINES=0 SHARD=0 SIZE=3072"),
    ("tt/fused/resid/kernels/step.rs", "K=3 NS=1 SP=2 YP=1 WRITE=0 FOLD=1 KEEP=1 Z=0 READS=1 FOURS=1 LINES=4 SHARD=0 SIZE=3072"),
    ("tt/fused/resid/kernels/step_go.rs", "K=3 NS=3 SP=1 YP=2 WRITE=1 FOLD=0 KEEP=0 Z=1 READS=2 FOURS=1 LINES=2 SHARD=3 SIZE=3072"),
    ("tt/fused/resid/kernels/step_go.rs", "K=3 NS=3 SP=1 YP=2 WRITE=1 FOLD=0 KEEP=0 Z=0 READS=1 FOURS=3 LINES=2 SHARD=1 SIZE=3072"),
    ("tt/fused/resid/kernels/step_go.rs", "K=3 NS=3 SP=1 YP=1 WRITE=0 FOLD=0 KEEP=0 Z=0 READS=1 FOURS=1 LINES=0 SHARD=1 SIZE=3072"),
    ("tt/fused/resid/kernels/summer.rs", "N=32 SUMS=2 INV=967486123 EPS=897988541 NORM=1"),
    ("tt/fused/resid/kernels/summer_go.rs", "N=32 SUMS=2 INV=966093483 EPS=925353388 NORM=0"),
    ("tt/fused/row_pick/kernels/chosen.rs", ""),
    ("tt/fused/row_pick/kernels/pick.rs", "BYTES=2"),
    ("tt/fused/samp_ctl/kernels/ctl.rs", "LANES=1 ROWS=3 CARDS=2 EMBEDS=1"),
    ("tt/fused/shared_expert/kernels/shared_expert.rs", ""),
    ("tt/fused/shared_expert/kernels/spread.rs", ""),
    ("tt/fused/sparse_attend/kernels/attend.rs", ""),
    ("tt/fused/spec_ctl/kernels/ctl.rs", "LANES=1 ROWS=3 CARDS=2 EMBEDS=1"),
    ("tt/fused/xcache/kernels/slot_copy.rs", "STAGING=16 SLOTS=28 RUN=192 CHUNK=12 WORDS=64 WEIGHT_BITS=4"),
    ("tt/fused/xcache/kernels/slot_copy.rs", "STAGING=16 SLOTS=28 RUN=192 CHUNK=6 WORDS=64 WEIGHT_BITS=8"),
    ("tt/fused/xlayout/kernels/relayout.rs", "KT=24 NT=64 BW=1 KS=1 ORDER=0 WEIGHT_BITS=4"),
    ("tt/fused/xlayout/kernels/relayout.rs", "KT=24 NT=64 BW=1 KS=1 ORDER=0 WEIGHT_BITS=8"),
]


def test_all_are_here():
    declared = {str(p.relative_to(NC95)) for p in NC95.rglob("*.rs") if re.search(r"^kernel! *\{", p.read_text(), re.M)}
    assert declared == {source for source, _ in KERNELS}


@pytest.mark.skipif(not FOLDER.is_dir(), reason=f"no {FOLDER}")
@pytest.mark.parametrize("source, constants", KERNELS)
def test_compiles(source, constants):
    r = subprocess.run([sys.executable, FOLDER / "tools" / "describe.py", NC95 / source, *constants.split()], capture_output=True, text=True)
    assert r.returncode == 0 and "KERNEL = " in r.stdout, r.stderr[-3000:]
