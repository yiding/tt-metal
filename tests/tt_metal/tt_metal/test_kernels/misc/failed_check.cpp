// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fails a check, hangs or finishes, as the host asks, for the tests of the host's failed-check report. Data movement or
// compute; on a compute core only the math processor takes part.
// The record is written by hand, since ASSERT is compiled out without the watcher.
// compile-time arg 0: L1 address of two words. Word 0 is the request: 0 finishes, 1 records a failed check and stops,
//                     2 stops without a record. The kernel sets word 1 to 7 when it finishes.

#include <cstdint>

#include "api/compile_time_args.h"
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "hostdev/dev_msgs.h"
#include "internal/hw_thread.h"

void kernel_main() {
#if !defined(COMPILE_FOR_TRISC) || defined(TRISC_MATH)
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_compile_time_arg_val(0));
    const uint32_t request = words[0];
    if (request == 1) {
        debug_assert_msg_t tt_l1_ptr* record = GET_MAILBOX_ADDRESS_DEV(watcher.assert_status);
        record->line_num = 1234;
        record->which = internal_::get_hw_thread_idx();
        record->tripped = DebugAssertTripped;
    }
    while (request != 0) {
        asm volatile("nop");
    }
    words[1] = 7;
#endif
}
