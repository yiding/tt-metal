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
//   XZ_IF(cond, name, stmts...)  the statements, inside a zone only when cond holds (off: the bare statements). Keep
//                     the whole invocation on ONE line: in a multi-line invocation the zone's hash and its #pragma
//                     message (the host's name map) take different __LINE__ values and the zone is lost (XI1 sim).
//   XZ_IF_BEGIN ... XZ_IF_END(cond, name)  the same for a multi-line body (zones on: the body becomes a lambda).
// A program holds 250 markers per RISC and a zone costs 2: the A cores' per-w1-unit zones (reader read, compute wait) are
// kept for column 0 only (XZ_IF), every column gets one x-rd-w1c zone, so an A core's reader / compute use ~18 + 4 nu
// markers (nu = expert groups): up to ~58 groups per call (tools/xi1_xidx_bench checks the count).
#pragma once
#if defined(XIDX_ZONES) && !defined(UCK_CHLKC_PACK)
#include "api/debug/kernel_profiler.hpp"
#define XZONE(name) DeviceZoneScopedN(name);
#define XZB(name) { DeviceZoneScopedN(name);
#define XZE }
#define XZ_IF(cond, name, ...)        \
    if (cond) {                        \
        DeviceZoneScopedN(name);       \
        __VA_ARGS__                    \
    } else {                           \
        __VA_ARGS__                    \
    }
#define XZ_IF_BEGIN { auto xz_body_ = [&]() __attribute__((always_inline)) {
#define XZ_IF_END(cond, name) }; if (cond) { DeviceZoneScopedN(name); xz_body_(); } else { xz_body_(); } }
#else
#define XZONE(name)
#define XZB(name)
#define XZE
#define XZ_IF(cond, name, ...) __VA_ARGS__
#define XZ_IF_BEGIN
#define XZ_IF_END(cond, name)
#endif
