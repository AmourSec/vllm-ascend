// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

// Cube side of the GLM-5.2 decode projection. X and W are row-major E4M3FN,
// each with a row-major array of E8M0 scale pairs (one pair per 64 values).
// All events here are local to an AIC. The AIVs use independent storage.
namespace HisparseQkv {
using namespace AscendC;

constexpr uint32_t INPUT = 6144;
constexpr uint32_t QUERY = 2048;
constexpr uint32_t KV = 576;
constexpr uint32_t MAX_M = 16;
constexpr uint32_t MAX_N = 128;
constexpr uint32_t STEP_K = 1536;
constexpr uint32_t MM_K = 256;
constexpr uint32_t PAIRS = INPUT / 64;
constexpr uint32_t WEIGHT_BASE = 128 * 1024;
constexpr uint32_t WEIGHT_TILE = MAX_N * STEP_K;
constexpr uint32_t L0_SLOT = 32 * 1024;
static_assert((MAX_M + MAX_N) * PAIRS * 2 + MAX_M * INPUT <= WEIGHT_BASE);
static_assert(WEIGHT_BASE + 2 * WEIGHT_TILE <= 512 * 1024);
static_assert(MAX_N * MM_K <= L0_SLOT);

__aicore__ inline void CopyData(const LocalTensor<fp8_e4m3fn_t> &dst, const GlobalTensor<fp8_e4m3fn_t> &src,
                               uint32_t rows, uint32_t width)
{
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = width;
    p.srcDValue = INPUT;
    p.dstNzC0Stride = (rows + 15) / 16 * 16;
    p.dstNzNStride = 1;
    DataCopy(dst, src, p);
}

__aicore__ inline void CopyScales(const LocalTensor<fp8_e8m0_t> &dst, GM_ADDR src, uint32_t rows)
{
    // Treat adjacent scale bytes as a single 16-bit word, without conversion.
    GlobalTensor<half> pairs;
    pairs.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(src), rows * PAIRS);
    Dn2NzParams p{};
    p.dnNum = 1;
    p.dValue = rows;
    p.nValue = PAIRS;
    p.srcDValue = PAIRS;
    p.dstNzC0Stride = PAIRS;
    p.dstNzNStride = 1;
    DataCopy(dst.ReinterpretCast<half>(), pairs, p);
}

__aicore__ inline void LoadMx(const LocalTensor<mx_fp8_e4m3_t> &l0, const LocalTensor<fp8_e4m3fn_t> &data,
                             const LocalTensor<fp8_e8m0_t> &scales, uint32_t groups, uint32_t dataK, uint32_t scaleK)
{
    LoadData2DParamsV2 p{};
    p.kStartPosition = dataK / 32;
    p.mStep = groups;
    p.kStep = MM_K / 32;
    p.srcStride = groups;
    p.dstStride = groups;
    p.ifTranspose = false;
    LoadData2DMxParams mx{};
    mx.yStartPosition = scaleK / 64;
    mx.xStep = groups;
    mx.yStep = MM_K / 64;
    mx.srcStride = PAIRS;
    mx.dstStride = MM_K / 64;
    LoadData(l0, data, scales, p, mx);
}

__aicore__ inline void Project(GM_ADDR x, GM_ADDR w, GM_ADDR xs, GM_ADDR ws, GM_ADDR out, uint32_t rows,
                             uint32_t n, uint32_t stride)
{
    GlobalTensor<fp8_e4m3fn_t> a, b;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t *>(x), rows * INPUT);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t *>(w), n * INPUT);
    GlobalTensor<bfloat16_t> y;
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out), (rows - 1) * stride + n);

    // Retain X and both scale arrays for all four K steps. Only W streams.
    LocalTensor<fp8_e4m3fn_t> a1(TPosition::A1, 0, MAX_M * INPUT);
    LocalTensor<fp8_e8m0_t> as1(TPosition::A1, MAX_M * INPUT, MAX_M * PAIRS * 2);
    LocalTensor<fp8_e8m0_t> bs1(TPosition::B1, MAX_M * (INPUT + PAIRS * 2), MAX_N * PAIRS * 2);
    LocalTensor<fp8_e4m3fn_t> b1(TPosition::B1, WEIGHT_BASE, 2 * WEIGHT_TILE);
    LocalTensor<mx_fp8_e4m3_t> a2(TPosition::A2, 0, 2 * L0_SLOT);
    LocalTensor<mx_fp8_e4m3_t> b2(TPosition::B2, 0, 2 * L0_SLOT);
    LocalTensor<float> c(TPosition::CO1, 0, MAX_M * MAX_N);

    CopyData(a1, a, rows, INPUT);
    CopyScales(as1, xs, rows);
    CopyScales(bs1, ws, n);
    CopyData(b1, b, n, STEP_K);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    for (uint32_t base = 0; base < INPUT; base += STEP_K) {
        const uint32_t bank = (base / STEP_K) & 1;
        // Prefetch the next weight tile before consuming this tile in MTE1.
        if (base + STEP_K < INPUT) {
            if (base != 0) {
                WaitFlag<HardEvent::MTE1_MTE2>(1 - bank);
            }
            CopyData(b1[(1 - bank) * WEIGHT_TILE], b[base + STEP_K], n, STEP_K);
            SetFlag<HardEvent::MTE2_MTE1>(1 - bank);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(bank);
        for (uint32_t step = 0; step < STEP_K; step += MM_K) {
            const uint32_t k = base + step;
            const uint32_t slot = (step / MM_K) & 1;
            WaitFlag<HardEvent::M_MTE1>(slot);
            LoadMx(a2[slot * L0_SLOT], a1, as1, 1, k, k);
            LoadMx(b2[slot * L0_SLOT], b1[bank * WEIGHT_TILE], bs1, n / 16, step, k);
            SetFlag<HardEvent::MTE1_M>(slot);
            WaitFlag<HardEvent::MTE1_M>(slot);
            MmadParams mm{};
            mm.m = rows;
            mm.n = n;
            mm.k = MM_K;
            mm.disableGemv = true;
            mm.cmatrixSource = false;
            mm.cmatrixInitVal = k == 0;
            mm.unitFlag = k + MM_K == INPUT ? 3 : 2;
            Mmad(c, a2[slot * L0_SLOT], b2[slot * L0_SLOT], mm);
            SetFlag<HardEvent::M_MTE1>(slot);
        }
        if (base + 2 * STEP_K < INPUT) {
            SetFlag<HardEvent::MTE1_MTE2>(bank);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp{};
    fp.mSize = rows;
    fp.nSize = n;
    fp.srcStride = MAX_M;
    fp.dstStride = stride;
    fp.quantPre = QuantMode_t::F322BF16;
    fp.unitFlag = 3;
    fp.params.ndNum = 1;
    Fixpipe<bfloat16_t, float, CFG_ROW_MAJOR>(y, c, fp);
}
} // namespace HisparseQkv

__aicore__ inline void HisparseQkvCube(GM_ADDR x, GM_ADDR w, GM_ADDR xs, GM_ADDR ws, GM_ADDR q, GM_ADDR kv,
                                     uint32_t rows)
{
    using namespace HisparseQkv;
    // Assign whole 16-column groups to a core. No projection tile crosses
    // the Q/KV boundary, so Fixpipe writes the two contiguous outputs directly.
    constexpr uint32_t minTiles = QUERY / MAX_N + (KV + MAX_N - 1) / MAX_N;
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t tiles = blocks < minTiles ? minTiles : blocks;
    const uint32_t qTiles = tiles * QUERY / (QUERY + KV);
    for (uint32_t tile = AscendC::GetBlockIdx(); tile < tiles; tile += blocks) {
        const bool isQ = tile < qTiles;
        const uint32_t stride = isQ ? QUERY : KV;
        const uint32_t index = isQ ? tile : tile - qTiles;
        const uint32_t count = isQ ? qTiles : tiles - qTiles;
        const uint32_t start = (stride / 16 * index / count) * 16;
        const uint32_t end = (stride / 16 * (index + 1) / count) * 16;
        const uint32_t col = (isQ ? 0 : QUERY) + start;
        if (start < end) {
            Project(x, w + col * INPUT, xs, ws + col * PAIRS * 2, (isQ ? q : kv) + start * sizeof(bfloat16_t),
                    rows, end - start, stride);
        }
    }
}
