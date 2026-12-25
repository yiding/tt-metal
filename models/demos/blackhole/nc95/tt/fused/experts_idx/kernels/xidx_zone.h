// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// XI1 measurement-only profiling zones for experts_idx (reader.cpp, writer.cpp, compute.cpp), on only when the program
// is built with the XIDX_ZONES define (NC95_XIDX_ZONES=1, experts_idx/__init__.py). kernels/gdp_zone.h's pattern:
//   XZONE(name)       a zone to the end of the enclosing scope (written without a trailing semicolon);
//   XZB(name) ... XZE a zone over the statements between them (its own scope only when zones are on: no declaration
//                     inside may be used after XZE).
// Off (the default), every macro expands to nothing, so the kernels' token streams are the zone-free source's.
// Compute: unpack and math threads only (DP12: the pack thread's zones overflowed the kernel-config ring).
// Per-unit zones (one per weight unit on the reader and per input wait on the compute) cost 2 markers each: a program
// holds 250 markers per RISC, so the A cores' reader / compute fit up to ~37 expert groups per call (tools/xi1_xidx_bench
// checks the count).
#pragma once
#if defined(XIDX_ZONES) && !defined(UCK_CHLKC_PACK)
#include "api/debug/kernel_profiler.hpp"
#define XZONE(name) DeviceZoneScopedN(name);
#define XZB(name) { DeviceZoneScopedN(name);
#define XZE }
#else
#define XZONE(name)
#define XZB(name)
#define XZE
#endif
