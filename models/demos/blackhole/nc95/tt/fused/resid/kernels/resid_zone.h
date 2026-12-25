// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NX1 measurement-only profiling zones for the fused residual-stream program (reader.cpp, writer.cpp, compute.cpp), on
// only when the program is built with the RESID_ZONES define (NC95_RESID_ZONES=1, resid/__init__.py run). The pattern
// of kernels/gdp_zone.h and moe_route's route_zone.h:
//   QZONE(name)       a zone to the end of the enclosing scope (written without a trailing semicolon);
//   QZB(name) ... QZE a zone over the statements between them (its own scope only when zones are on: no declaration
//                     inside may be used after QZE).
// Off (the default), every macro expands to nothing, so the kernels' token streams are the zone-free source's.
// Keep every invocation on ONE line (XI1: a split invocation's hash and its #pragma message take different __LINE__
// values and the zone is lost). Compute: unpack and math threads only (DP12: pack-thread zones overflowed the ring).
// Names start with "rs-" (RT1's moe_route zones use "r-"). Markers: at most 2 reads per program, so a RISC records at
// most 13 zones (26 markers) per program, far below the 250-marker limit.
#pragma once
#if defined(RESID_ZONES) && !defined(UCK_CHLKC_PACK)
#include "api/debug/kernel_profiler.hpp"
#define QZONE(name) DeviceZoneScopedN(name);
#define QZB(name) { DeviceZoneScopedN(name);
#define QZE }
#else
#define QZONE(name)
#define QZB(name)
#define QZE
#endif
