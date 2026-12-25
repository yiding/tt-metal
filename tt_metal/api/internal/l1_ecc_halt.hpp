// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>

#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::tt_metal {
class MetalContext;
namespace distributed {
class MeshDevice;
}  // namespace distributed
}  // namespace tt::tt_metal

// Internal, unstable API - read the stability/usage conditions in tt_metal/api/internal/README.md
namespace tt::tt_metal::internal {

// Guards one host wait loop against a Blackhole Tensix core that has stopped for good. Once the wait has been stalled
// for about 3 s, and every 3 s after that, it reads two kinds of records and throws std::runtime_error if one is set:
// - L1 ECC halts (l1_ecc_halt_slot_t::record) of the watched chips; the error names the chip, core and cause. Silicon
//   only, and off with TT_METAL_DISABLE_L1_ECC_HALT=1.
// - Failed checks of kernels (watcher_msg_t::assert_status) of all chips, since a chip can stall on a core that stopped
//   on another chip; the error names the chip, core, processor, line and kernel. Silicon and simulator. Off when the
//   watcher is on, which then reports these records itself.
// After any wait has reported a stopped core, every other wait throws at once. A no-op off Blackhole.
class L1EccHaltWatch {
public:
    // Watches one chip.
    L1EccHaltWatch(MetalContext& ctx, ChipId device_id);
    // Watches the mesh's chips. A null mesh_device disables the watch.
    explicit L1EccHaltWatch(const distributed::MeshDevice* mesh_device);

    // Call on every iteration of the wait that has not finished yet. Reads the device only once the wait has been
    // stalled for a while (see above). Throws if a stopped core is found.
    void poll();
    // Reads the records now and throws if one is set. Call before a loop's own timeout throws.
    void check_now();

private:
    MetalContext* ctx_ = nullptr;                           // null when both checks are off
    const distributed::MeshDevice* mesh_device_ = nullptr;  // set by the mesh constructor
    ChipId device_id_ = 0;                                  // the watched chip otherwise
    uint32_t polls_ = 0;
    std::chrono::steady_clock::time_point next_check_;
};

}  // namespace tt::tt_metal::internal
