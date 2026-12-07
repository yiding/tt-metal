// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Profiling zones for the GDN decode kernels: GZONE(name) is a device-profiler zone when the program is built with
// the GDN_ZONES define (QWEN38_GDN_ZONES=1 adds it to every fused kernel), and nothing otherwise.
#pragma once
#if defined(GDN_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define GZONE(name) DeviceZoneScopedN(name)
#else
#define GZONE(name)
#endif
