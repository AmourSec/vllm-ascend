/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef SPARSE_FLASH_ATTENTION_TORCH_ADPT_H
#define SPARSE_FLASH_ATTENTION_TORCH_ADPT_H

namespace vllm_ascend {

namespace {

std::tuple<at::Tensor, at::Tensor, at::Tensor> construct_sparse_flash_attention_output_tensor(
    const at::Tensor &query, const at::Tensor &key,
    const std::string &layout_query_str, const std::string &layout_kv_str, bool return_softmax_lse)
{
    constexpr int64_t SIZE = 8;
    constexpr int64_t DIM_0 = 0;
    constexpr int64_t DIM_1 = 1;
    constexpr int64_t DIM_2 = 2;
    constexpr int64_t DIM_3 = 3;
    constexpr int64_t DIM_4 = 4;

    TORCH_CHECK(layout_query_str == "BSND" || layout_query_str == "TND",
                "The layout of query only support BSND and TND, but got ",
                layout_query_str);
    for (size_t i = 0; i < query.sizes().size(); i++) {
        TORCH_CHECK(query.size(i) > 0,
                    "All values within query's shape should be greater "
                    "than 0, but shape[",
                    i, "] is ", query.size(i));
    }

    at::SmallVector<int64_t, SIZE> output_size;
    if (layout_query_str == "TND") {
        TORCH_CHECK(query.dim() == DIM_3,
                    "When the layout of query is TND, the query dimension must be 3, but got ",
                    query.dim());
        output_size = {query.size(DIM_0), query.size(DIM_1),
                       query.size(DIM_2)};
    } else {
        TORCH_CHECK(query.dim() == DIM_4,
                    "When the layout of query is BSND, the query dimension must be 4, but got ",
                    query.dim());
        output_size = {query.size(DIM_0), query.size(DIM_1),
                       query.size(DIM_2), query.size(DIM_3)};
    }

    at::Tensor attention_output =
        at::empty(output_size, query.options().dtype(query.dtype()));
    at::SmallVector<int64_t, SIZE> softmax_size;
    if (return_softmax_lse) {
        if (query.dim() == DIM_3) {
            const auto kv_head_num =
                layout_kv_str == "PA_BSND" ? key.size(DIM_2) : key.size(DIM_1);
            softmax_size = {
                kv_head_num,
                query.size(DIM_0),
                query.size(DIM_1) / kv_head_num,
            };
        } else {
            softmax_size = {
                query.size(DIM_0),
                key.size(DIM_2),
                query.size(DIM_1),
                query.size(DIM_2) / key.size(DIM_2),
            };
        }
    } else {
        softmax_size = {0};
    }

    at::Tensor softmax_max =
        at::empty(softmax_size, query.options().dtype(at::kFloat));
    at::Tensor softmax_sum =
        at::empty(softmax_size, query.options().dtype(at::kFloat));
    return std::tuple<at::Tensor, at::Tensor, at::Tensor>(
        attention_output, softmax_max, softmax_sum);
}

}  // namespace

static std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_sparse_flash_attention_impl(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
    const at::Tensor &sparse_indices, double scale_value,
    const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query,
    const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope,
    const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv,
    int64_t sparse_mode, int64_t pre_tokens, int64_t next_tokens,
    int64_t attention_mode, bool return_softmax_lse, bool allow_scatter)
{
    TORCH_CHECK(query.numel() > 0, "Tensor query is empty.");
    TORCH_CHECK(key.numel() > 0, "Tensor key is empty.");
    TORCH_CHECK(value.numel() > 0, "Tensor value is empty.");
    TORCH_CHECK(sparse_indices.numel() > 0, "Tensor sparse_indices is empty.");

    std::string layout_query_str = std::string(layout_query);
    std::string layout_kv_str = std::string(layout_kv);
    TORCH_CHECK((layout_kv_str == "PA_BSND_SCATTER") == allow_scatter,
                "PA_BSND_SCATTER requires the mutable Hot cache operator.");

    auto sparse_flash_attention_output =
        construct_sparse_flash_attention_output_tensor(
            query, key, layout_query_str, layout_kv_str, return_softmax_lse);
    at::Tensor attention_output = std::get<0>(sparse_flash_attention_output);
    at::Tensor softmax_max = std::get<1>(sparse_flash_attention_output);
    at::Tensor softmax_sum = std::get<2>(sparse_flash_attention_output);

    // convert str
    char *layout_query_ptr = const_cast<char *>(layout_query_str.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_str.c_str());

    EXEC_NPU_CMD(
        aclnnSparseFlashAttentionVllm,
        query,
        key,
        value,
        sparse_indices,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        query_rope,
        key_rope,
        scale_value,
        sparse_block_size,
        layout_query_ptr,
        layout_kv_ptr,
        sparse_mode,
        pre_tokens,
        next_tokens,
        attention_mode,
        return_softmax_lse,
        attention_output,
        softmax_max,
        softmax_sum);
    return std::tuple<at::Tensor, at::Tensor, at::Tensor>(
        attention_output, softmax_max, softmax_sum);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_sparse_flash_attention(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
    const at::Tensor &sparse_indices, double scale_value,
    const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &actual_seq_lengths_query,
    const c10::optional<at::Tensor> &actual_seq_lengths_kv,
    const c10::optional<at::Tensor> &query_rope,
    const c10::optional<at::Tensor> &key_rope, int64_t sparse_block_size,
    c10::string_view layout_query, c10::string_view layout_kv,
    int64_t sparse_mode, int64_t pre_tokens, int64_t next_tokens,
    int64_t attention_mode, bool return_softmax_lse)
{
    return npu_sparse_flash_attention_impl(
        query, key, value, sparse_indices, scale_value, block_table, actual_seq_lengths_query,
        actual_seq_lengths_kv, query_rope, key_rope, sparse_block_size, layout_query, layout_kv,
        sparse_mode, pre_tokens, next_tokens, attention_mode, return_softmax_lse, false);
}

at::Tensor hisparse_scatter_sfa(
    const at::Tensor &query, const at::Tensor &hot, const at::Tensor &payload,
    const at::Tensor &sparse_indices, const at::Tensor &destinations, const at::Tensor &counts,
    const at::Tensor &query_ends, const at::Tensor &lengths, const at::Tensor &query_rope,
    double scale_value, int64_t stride_rows)
{
    TORCH_CHECK(query.dim() == 3 && query.size(2) == 512 && query.scalar_type() == at::kBFloat16,
                "Expected BF16 HiSparse query [rows,heads,512]");
    const auto rows = query.size(0);
    TORCH_CHECK(rows > 0 && rows <= INT32_MAX / 2048 && stride_rows >= 128 &&
                stride_rows <= INT32_MAX && stride_rows % 128 == 0, "Invalid HiSparse row count or Hot stride");
    for (const auto *t : {&query, &payload, &sparse_indices, &destinations, &counts,
                          &query_ends, &lengths, &query_rope}) {
        TORCH_CHECK(t->device() == hot.device() && !hot.is_alias_of(*t),
                    "HiSparse inputs must be on the cache device and cannot alias the mutable Hot cache");
    }
    TORCH_CHECK(hot.scalar_type() == at::kBFloat16 && hot.is_contiguous() && hot.dim() == 4 &&
                hot.size(0) > 0 && hot.size(0) <= INT32_MAX / 128 && hot.size(1) == 128 &&
                hot.size(2) == 1 && hot.size(3) == 576, "Expected dense BF16 Hot [pages,128,1,576]");
    TORCH_CHECK(payload.scalar_type() == at::kBFloat16 && payload.is_contiguous() && payload.dim() == 4 &&
                payload.size(0) >= rows * 2048 && payload.size(0) <= INT32_MAX && payload.size(1) == 1 &&
                payload.size(2) == 1 && payload.size(3) == 576, "Expected full BF16 payload [capacity,1,1,576]");
    TORCH_CHECK(query_rope.scalar_type() == at::kBFloat16 &&
                query_rope.sizes() == at::IntArrayRef({rows, query.size(1), 64}), "Invalid HiSparse query RoPE");
    for (const auto *t : {&sparse_indices, &destinations, &counts, &query_ends, &lengths}) {
        TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous(), "Expected dense int32 HiSparse descriptors");
    }
    // The wide table carries compact physical destinations followed by a
    // unique writer per packet row. Keep the raw logical-slot ABI as well.
    const bool routed = rows <= 32 && destinations.sizes() == at::IntArrayRef({rows, 4096});
    TORCH_CHECK(sparse_indices.sizes() == at::IntArrayRef({rows, 1, 2048}) &&
                (routed || destinations.sizes() == at::IntArrayRef({rows, 2048})) &&
                counts.sizes() == at::IntArrayRef({rows}) &&
                query_ends.sizes() == counts.sizes() && lengths.sizes() == counts.sizes(),
                "Invalid HiSparse scatter plan or sequence lengths");
    // The existing ACLNN schema carries counts through its BF16 key_rope slot.
    // This view preserves every int32 bit and does not enqueue a conversion.
    auto counts_view = counts.view(at::kBFloat16).view({rows, 1, 1, 2});
    return std::get<0>(npu_sparse_flash_attention_impl(
        query, hot, payload, sparse_indices, scale_value, destinations, query_ends, lengths,
        query_rope, counts_view, 1, "TND", "PA_BSND_SCATTER", 3, stride_rows, INT64_MAX, 2, false, true));
}
}  // namespace vllm_ascend

#endif  // SPARSE_FLASH_ATTENTION_TORCH_ADPT_H
