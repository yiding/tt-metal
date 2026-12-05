// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "hostdevcommon/config.hpp"
#include "moe_compute_device_operation_types.hpp"
#include "moe_compute_program_factory.hpp"

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

// The most tokens one call of the ring program takes: TOKEN_SIZE x data-parallel x token-parallel cores, the rows of
// the combine cores' shared L1 buffer. The expert rows path takes more (its rows go to DRAM).
uint32_t moe_compute_ring_max_tokens(const MoEComputeParams& args);

// The expert weights' dtype rule of both paths: W0/W1 and W2 share one dtype, BFLOAT4_B or BFLOAT8_B. The first rule
// the two tensors break, with their dtypes, or nullopt.
std::optional<std::string> moe_weight_dtype_refusal(const ttnn::Tensor& w0_w1, const ttnn::Tensor& w2);

// The circular-buffer format of the expert weights (Bfp4_b or Bfp8_b) and its tile bytes: the weights' dtype.
tt::DataFormat moe_weight_format(const ttnn::Tensor& weights);
uint32_t moe_weight_tile_bytes(const ttnn::Tensor& weights);

// The shape's weight transaction (moe_ring::tiles_per_txn_for_shape, which does not depend on the dtype, so the
// prepared layout does not either) must fit one NoC packet at the weights' tile size: BFLOAT8_B is refused at the
// 20-tile shape (20 x 1088 B > 16 KB). Both paths read that layout. The reason, or nullopt.
std::optional<std::string> moe_weight_txn_refusal(
    uint32_t hidden_tiles,
    uint32_t intermediate_tiles,
    bool has_bias,
    uint32_t num_cores,
    tt::DataFormat weight_format);

struct MoEComputeDeviceOperation {
    using operation_attributes_t = MoEComputeParams;
    using tensor_args_t = MoEComputeInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;
    using program_factory_t = std::variant<MoEComputeMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // Every check of a moe_compute call except the ring program's token limit (moe_compute_ring_max_tokens): the
    // expert rows path's programs validate with this.
    static void validate_call(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<Tensor> moe_compute(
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
    const std::optional<CoreRangeSet>& mux_core_range_set,
    const std::optional<ttnn::MemoryConfig>& output_memory_config,
    const std::optional<ttnn::Tensor>& optional_output_tensor,
    const std::optional<GlobalSemaphore>& optional_cross_device_semaphore,
    const std::optional<ttnn::experimental::prim::detail::MoEActivationFunction>& activation_type = std::nullopt,
    bool compute_only = false,
    const std::optional<uint32_t>& bh_ring_size = std::nullopt,
    const std::optional<uint32_t>& num_shared_experts_per_device = std::nullopt,
    const std::optional<float>& activation_limit = std::nullopt,
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::LoFi,
    bool fp32_dest_acc_en = false,
    bool placement_outputs = true);

using ttnn::experimental::prim::get_moe_combine_cores;
using ttnn::experimental::prim::get_moe_tilize_drain_core;
using ttnn::experimental::prim::get_moe_worker_mcast_bounding_box;

}  // namespace ttnn::prim
