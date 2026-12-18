// probe: write out tiles (cb 16) to o pages 0..n-1
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto O = TensorAccessor(o_args, o_addr);
    for (uint32_t t = 0; t < n; ++t) {
        CircularBuffer(16).wait_front(1);
        noc_async_write(CircularBuffer(16).get_read_ptr(), O.get_noc_addr(t), 4096);
        noc_async_write_barrier();
        CircularBuffer(16).pop_front(1);
    }
}
