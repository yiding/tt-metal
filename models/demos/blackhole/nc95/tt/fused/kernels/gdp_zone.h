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

// rb1 measurement only (GDP_READ_ZONES with GDP_ZONES; NC95_GDP_READ_ZONES=1): the reader's read groups get their own
// transaction ids (1 gates, 2 conv inputs, 3 state, 4 z / o_norm), all still issued back to back; before the call's
// barrier the reader waits for them one by one in zones (each end: that group and every earlier-waited one landed) and
// records one timestamped word, RZ_INFO: head | d << 8 | row0 << 12 | first state page << 20 | state tiles << 32 |
// noc << 40 | first conv page << 44 (bank = page % NUM_DRAM_BANKS for interleaved DRAM). Each use alone on one line.
#if defined(GDP_READ_ZONES) && defined(GDP_ZONES) && !defined(UCK_CHLKC_PACK)
#define RZ_TRID(t) noc_async_read_set_trid(t);
#define RZ_WAIT(name, t) { DeviceZoneScopedN(name); noc_async_read_barrier_with_trid(t); }
#define RZ_INFO(name, v) DeviceTimestampedData(name, (v));
#else
#define RZ_TRID(t)
#define RZ_WAIT(name, t)
#define RZ_INFO(name, v)
#endif
