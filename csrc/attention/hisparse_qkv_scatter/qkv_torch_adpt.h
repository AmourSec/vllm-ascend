// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" void launch_hisparse_qkv_scatter(
    void *stream, uint8_t *x, uint8_t *w, uint8_t *xs, uint8_t *ws, uint8_t *payload, uint8_t *hot,
    uint8_t *destination, uint8_t *counts, uint8_t *q, uint8_t *kv, uint32_t rows, uint32_t capacity, uint64_t stride);

namespace vllm_ascend {
inline std::tuple<at::Tensor, at::Tensor> hisparse_qkv_scatter(
    const at::Tensor &x, const at::Tensor &w, const at::Tensor &xs, const at::Tensor &ws, const at::Tensor &payload,
    const at::Tensor &hot, const at::Tensor &destination, const at::Tensor &counts)
{
    TORCH_CHECK(x.device().type() == at::kPrivateUse1 && x.dim() == 2 && x.size(1) == 6144 &&
                x.size(0) > 0 && x.size(0) <= 16, "Expected NPU projection input [1..16, 6144]");
    const int64_t m = x.size(0);
    TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn && w.scalar_type() == x.scalar_type() &&
                w.sizes() == at::IntArrayRef({2624, 6144}), "Expected E4M3FN projection weights [2624, 6144]");
    TORCH_CHECK(xs.scalar_type() == at::kByte && ws.scalar_type() == at::kByte &&
                xs.sizes() == at::IntArrayRef({m, 96, 2}) && ws.sizes() == at::IntArrayRef({2624, 96, 2}),
                "Expected row-major E8M0 scale pairs");
    TORCH_CHECK(hot.device() == x.device() && hot.scalar_type() == at::kBFloat16 && hot.dim() == 3 &&
                hot.size(0) > 0 && hot.size(0) <= INT32_MAX / 128 && hot.size(1) == 128 && hot.size(2) == 576 &&
                hot.stride(0) >= 128 * 576 && hot.stride(0) % 576 == 0 && hot.stride(1) == 576 && hot.stride(2) == 1,
                "Expected BF16 Hot cache with whole rows and non-overlapping pages");
    TORCH_CHECK(payload.scalar_type() == at::kBFloat16 && payload.dim() == 4 && payload.size(0) >= m * 2048 &&
                payload.sizes().slice(1) == at::IntArrayRef({1, 1, 576}), "Insufficient BF16 packet capacity");
    TORCH_CHECK(destination.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
                destination.sizes() == at::IntArrayRef({m, 2048}) && counts.sizes() == at::IntArrayRef({m}),
                "Expected int32 destinations [M, 2048] and counts [M]");
    // is_contiguous() describes logical strides only. The kernel addresses raw ND storage.
    auto checkLayout = [](const at::Tensor &tensor) {
        const auto format = at_npu::native::custom_ops::get_npu_format(tensor);
        TORCH_CHECK(format == 0 || format == 2, "HiSparse QKV requires linear storage, got NPU format ", format);
    };
    checkLayout(hot);
    const auto begin = reinterpret_cast<uintptr_t>(hot.data_ptr());
    const auto end = begin + ((hot.size(0) - 1) * hot.stride(0) + 128 * 576) * hot.element_size();
    for (const auto *t : {&x, &w, &xs, &ws, &payload, &destination, &counts}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous(), "Expected contiguous inputs on the same NPU");
        checkLayout(*t);
        const auto ptr = reinterpret_cast<uintptr_t>(t->data_ptr());
        TORCH_CHECK(ptr + t->nbytes() <= begin || ptr >= end, "Projection and refill inputs must not alias Hot");
    }
    auto q = at::empty({m, 2048}, hot.options());
    auto kv = at::empty({m, 576}, hot.options());
    const auto stream = c10_npu::getCurrentNPUStream(x.device().index());
    auto submit = [=]() -> int {
        auto data = [](const at::Tensor &t) { return static_cast<uint8_t *>(t.data_ptr()); };
        launch_hisparse_qkv_scatter(stream.stream(false), data(x), data(w), data(xs), data(ws), data(payload),
                                    data(hot), data(destination), data(counts), data(q), data(kv), m,
                                    hot.size(0) * 128, hot.stride(0));
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("HiSparseQkvScatter", submit);
    return {q, kv};
}
} // namespace vllm_ascend
