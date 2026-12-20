// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// DP12 measurement-only profiling zones for the GDP decode step (q38fn GZ1's gdn_zone.h pattern), on only when the
// program is built with the GDP_ZONES define (NC95_GDP_ZONES=1 adds it to gdp_step's kernels, gdp_step/__init__.py):
//   GZONE(name)       a zone to the end of the enclosing scope (written without a trailing semicolon);
//   GZB(name) ... GZE a zone over the statements between them (its own scope only when zones are on).
// Off (the default), every macro expands to nothing, so the kernel's token stream is the zone-free source's: an
// empty { } scope alone changed register allocation in 4 of 12 compute ELFs on the simulator build (DP12 check).
// Zones go on the unpack and math threads only: with the pack thread's too the program's kernel text (+13 KB over
// the three TRISCs) overflowed the default 69 KiB kernel-config ring by 944 B.
#pragma once
#if defined(GDP_ZONES) && !defined(UCK_CHLKC_PACK)
#include "api/debug/kernel_profiler.hpp"
#define GZONE(name) DeviceZoneScopedN(name);
#define GZB(name) { DeviceZoneScopedN(name);
#define GZE }
#else
#define GZONE(name)
#define GZB(name)
#define GZE
#endif
