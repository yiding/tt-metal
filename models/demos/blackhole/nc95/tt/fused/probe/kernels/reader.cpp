// probe: read tiles 0..n-1 of a (cb 0), b (cb 1), c (cb 2)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0), b_addr = get_arg_val<uint32_t>(1), c_addr = get_arg_val<uint32_t>(2);
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto A = TensorAccessor(a_args, a_addr);
    const auto B = TensorAccessor(b_args, b_addr);
    const auto C = TensorAccessor(c_args, c_addr);
    for (uint32_t cb = 0; cb < 4; ++cb) CircularBuffer(cb).reserve_back(1);
    noc_async_read(A.get_noc_addr(0), CircularBuffer(0).get_write_ptr(), 4096);
    noc_async_read(B.get_noc_addr(0), CircularBuffer(1).get_write_ptr(), 4096);
    noc_async_read(C.get_noc_addr(0), CircularBuffer(2).get_write_ptr(), 4096);
    noc_async_read(C.get_noc_addr(0), CircularBuffer(3).get_write_ptr(), 4096);
    noc_async_read_barrier();
    for (uint32_t cb = 0; cb < 4; ++cb) CircularBuffer(cb).push_back(1);
}
