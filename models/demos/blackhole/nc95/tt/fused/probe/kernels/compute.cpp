// probe of FPU precision with fp32 operands: out0 = matmul(a, b); out1 = c (copied exact) + matmul(a, b);
// out2 = mul_tiles(a, b) (eltwise FPU); out3 = transpose(a)
#include <cstdint>
#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
using namespace ckernel;
void kernel_main() {
    constexpr uint32_t a = 0, b = 1, c = 2, o = 16;
    compute_kernel_hw_startup(a, b, o);
    CircularBuffer(a).wait_front(1); CircularBuffer(b).wait_front(1); CircularBuffer(c).wait_front(1); CircularBuffer(3).wait_front(1);
    pack_reconfig_data_format(o);
    for (uint32_t m = 0; m < 7; ++m) {
        tile_regs_acquire();
        if (m == 1) { reconfig_data_format_srca(c); copy_init(c); copy_tile(c, 0, 0); }
        if (m <= 1) {
            reconfig_data_format<SrcOrder::Reverse>(a, b);
            matmul_init(a, b);
            matmul_tiles(a, b, 0, 0, 0);
        } else if (m == 4) {
            // a @ b + c @ b  (c via the matmul path: second matmul call accumulating in DST)
            reconfig_data_format<SrcOrder::Reverse>(a, b);
            matmul_init(a, b);
            matmul_tiles(a, b, 0, 0, 0);
            reconfig_data_format<SrcOrder::Reverse>(3, b);
            matmul_init(3, b);
            matmul_tiles(3, b, 0, 0, 0);
        } else if (m == 5) {
            // a * bcast_cols(b) + a * bcast_cols(c)  (two eltwise calls accumulating in DST)
            reconfig_data_format(a, b);
            mul_bcast_cols_init(a, b);
            mul_tiles_bcast_cols(a, b, 0, 0, 0);
            mul_tiles_bcast_cols(a, 3, 0, 0, 0);
        } else if (m == 6) {
            // row sums of a + row sums of c3 (reduce with the scaler b = 1.0)
            reconfig_data_format(b, a);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(a, b, o);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(a, b, 0, 0, 0);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(3, b, 0, 0, 0);
        } else if (m == 2) {
            reconfig_data_format(a, b); mul_init(a, b); mul_tiles(a, b, 0, 0, 0);
        } else {
            reconfig_data_format_srca(a); transpose_init(a); transpose_tile(a, 0, 0);
        }
        tile_regs_commit(); tile_regs_wait();
        CircularBuffer(o).reserve_back(1); pack_tile(0, o); CircularBuffer(o).push_back(1);
        tile_regs_release();
        if (m == 6) { reduce_uninit(); }
    }
}
