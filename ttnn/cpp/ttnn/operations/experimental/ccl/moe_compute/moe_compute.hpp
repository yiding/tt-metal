// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "ttnn/types.hpp"
#include "device/kernels/moe_ring_common.h"
#include "device/hostdevcommon/config.hpp"

namespace ttnn::experimental {

std::vector<ttnn::Tensor> moe_compute(
    const ttnn::Tensor& tilize_input_tensor,
    const ttnn::Tensor& tilize_expert_indices_tensor,
    const ttnn::Tensor& tilize_expert_scores_tensor,
    const ttnn::Tensor& tilize_expert_mapping_tensor,
    const ttnn::Tensor& matmul_w0_w1_tensor,
    const ttnn::Tensor& matmul_w2_tensor,
    uint32_t layer_id,
    uint32_t output_height_shard_dim,
    uint32_t intermediate_size,
    bool has_bias,
    const std::optional<uint32_t>& cluster_axis,
    const std::optional<tt::tt_fabric::Topology>& topology,
    const std::optional<uint32_t>& num_links,
    const std::optional<ttnn::CoreRangeSet>& mux_core_range_set,
    const std::optional<ttnn::MemoryConfig>& output_memory_config,
    const std::optional<ttnn::Tensor>& optional_output_tensor,
    const std::optional<ttnn::GlobalSemaphore>& optional_cross_device_semaphore,
    const std::optional<ttnn::experimental::prim::detail::MoEActivationFunction>& activation_type = std::nullopt,
    bool compute_only = false,
    const std::optional<uint32_t>& num_shared_experts_per_device = std::nullopt,
    const std::optional<float>& activation_limit = std::nullopt,
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::LoFi,
    bool fp32_dest_acc_en = false,
    bool placement_outputs = true,
    const std::optional<uint32_t>& weight_tiles_per_txn = std::nullopt);

// What this build's moe_compute takes beyond its first form, for callers that must refuse a build without it (a packed
// layout or weight dtype an older build would misread):
//   "expert_weights_bfloat8_b": BFLOAT8_B expert weights (W0/W1 and W2 of one dtype, BFLOAT4_B or BFLOAT8_B)
//   "weight_tiles_per_txn":     the weight_tiles_per_txn argument (and get_weight_mem_configs'), the padding-free
//                               16-tile layout (kPaddingFreeTilesPerTxn)
std::vector<std::string> moe_compute_capabilities();

std::vector<ttnn::CoreCoord> get_moe_combine_cores(
    ttnn::MeshDevice* mesh_device,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set = CoreRangeSet());

ttnn::CoreCoord get_moe_tilize_drain_core(
    ttnn::MeshDevice* mesh_device,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set = CoreRangeSet());

ttnn::CoreRange get_moe_worker_mcast_bounding_box(
    ttnn::MeshDevice* mesh_device,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set = CoreRangeSet());

}  // namespace ttnn::experimental
