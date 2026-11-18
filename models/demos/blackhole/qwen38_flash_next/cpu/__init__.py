# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CPU routed-expert MoE over the BF4 group cache (decode of offloaded layers). See ``moe.Qwen38CpuMoE``."""

from models.demos.blackhole.qwen38_flash_next.cpu.moe import Qwen38CpuMoE, default_threads

__all__ = ["Qwen38CpuMoE", "default_threads"]
