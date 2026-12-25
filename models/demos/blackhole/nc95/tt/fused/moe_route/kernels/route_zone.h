// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// RT1 (DP14 item 3) measurement-only profiling zones for the multi-core moe_route (mc_*.cpp), on only when the program
// is built with the ROUTE_ZONES define (NC95_ROUTE_ZONES=1, moe_route/__init__.py run_mc). kernels/gdp_zone.h's pattern:
//   RZONE(name)       a zone to the end of the enclosing scope (written without a trailing semicolon);
//   RZB(name) ... RZE a zone over the statements between them (its own scope only when zones are on: no declaration
//                     inside may be used after RZE).
// Off (the default), every macro expands to nothing, so the kernels' token streams are the zone-free source's (an empty
// { } scope alone changed register allocation in DP12). Compute: unpack and math threads only (DP12: the pack thread's
// zones overflowed the kernel-config ring).
#pragma once
#if defined(ROUTE_ZONES) && !defined(UCK_CHLKC_PACK)
#include "api/debug/kernel_profiler.hpp"
#define RZONE(name) DeviceZoneScopedN(name);
#define RZB(name) { DeviceZoneScopedN(name);
#define RZE }
#else
#define RZONE(name)
#define RZB(name)
#define RZE
#endif
