# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 with images: the class that a launch with NC95_VLLM_VISION_DEVICE serves (tools/nc95_vllm_serve.sh names it in
TT_MODEL_CLASS_OVERRIDES). A class of its own, not a switch in NC95ForCausalLM: vLLM keeps a class's facts (whether it is
multimodal) in ~/.cache/vllm/modelinfos under its name and its source's hash, so with one class a launch would find what
the last launch with the other setting left there."""

from models.demos.blackhole.nc95.tools import nc95_vllm_vision
from models.demos.blackhole.nc95.tools.nc95_vllm import NC95ForCausalLM


class NC95ImagesForCausalLM(NC95ForCausalLM):
    """NC95ForCausalLM behind vLLM's Pixtral processor"""

    images = True


nc95_vllm_vision.register_multimodal(NC95ImagesForCausalLM)
nc95_vllm_vision.register_media_connector()
nc95_vllm_vision.host_top_k_top_p_without_triton()
