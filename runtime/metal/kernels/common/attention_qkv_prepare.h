#pragma once

#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/rms_inverse.h"

// One head of one packed row a threadgroup of HeadDim / 2 threads: each thread holds a rotated pair in registers,
// avoiding threadgroup staging and its barrier.
template <uint QHeads, uint KHeads, uint HeadDim, uint RotaryPairs, bool Gated, class W, typename CacheElement,
          bool ValuesTokenMajor, class Epsilon = RmsEpsilon, bool GatesAfterQueries = false>
inline void full_qkv_storage_phase(
    device const bfloat *qkv, device const W *q_norm,
    device const W *k_norm, device const float *rope_cos,
    device const float *rope_sin, device bfloat *queries,
    device const SplashKvPage *page_table, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, threadgroup float *reductions,
    threadgroup float *maxima, uint3 group, uint thread_index, uint lane, uint simd_group) {
#pragma clang fp reassociate(off)
  static_assert(QHeads % KHeads == 0);
  static_assert(HeadDim % 64 == 0, "paired QKV storage runs HeadDim / 2 threads in full simdgroups");
  static_assert(2 * RotaryPairs <= HeadDim, "the rotated pairs are dimensions of the head");
  static_assert(Gated || !GatesAfterQueries, "an ungated projection holds no gates");
  constexpr uint PairBlock = RotaryPairs ? RotaryPairs : 32;
  static_assert(PairBlock % 32 == 0 && (HeadDim / 2) % PairBlock == 0,
                "rotated pairs align with 32-lane simdgroups");
  constexpr uint QStride = Gated && !GatesAfterQueries ? 2 * HeadDim : HeadDim;
  constexpr uint QWidth = (Gated ? 2 : 1) * QHeads * HeadDim, KWidth = KHeads * HeadDim;
  constexpr uint PackedStride = QWidth + 2 * KWidth;
  const uint sequence_row = group.y;
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  const bool query = group.x < QHeads;
  const bool stores =
      !query && splash_attention_rows_valid(params, sequence) && sequence_row < sequence.row_bound;
  const SplashKvPage page = stores ? splash_store_page(page_table, sequence, sequence_row) : SPLASH_KV_PAGE_ABSENT;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (sequence_row >= rows.rows || (!query && !stores))
    return;
  const uint head_index = query ? group.x : group.x - QHeads;
  const ulong packed = ulong(rows.first) + sequence_row;
  device const bfloat *source =
      query ? qkv + packed * PackedStride + head_index * QStride
            : qkv + packed * PackedStride + QWidth + head_index * HeadDim;
  device const W *weight = query ? q_norm : k_norm;

  const uint first_index = (thread_index / PairBlock) * (2 * PairBlock) + (thread_index % PairBlock);
  const uint second_index = first_index + PairBlock;
  const float first_element = float(source[first_index]);
  const float second_element = float(source[second_index]);
  const bfloat first_value = query ? bfloat(0.0f) : source[KWidth + first_index];
  const bfloat second_value = query ? bfloat(0.0f) : source[KWidth + second_index];
  const float inverse = rms_inverse_of_pair<HeadDim / 32, Epsilon>(
      first_element * first_element, second_element * second_element, HeadDim, reductions, lane,
      first_index >> 5, second_index >> 5);
  bfloat first_result = bfloat(first_element * inverse * float(weight[first_index]));
  bfloat second_result = bfloat(second_element * inverse * float(weight[second_index]));
  if constexpr (RotaryPairs != 0) {
    if (thread_index < RotaryPairs) {
      const float first = float(first_result), second = float(second_result);
      const float cosine = rope_cos[packed * RotaryPairs + thread_index];
      const float sine = rope_sin[packed * RotaryPairs + thread_index];
      first_result = bfloat(first * cosine - second * sine);
      second_result = bfloat(second * cosine + first * sine);
    }
  }
  if (query) {
    const uint kv_head = head_index / (QHeads / KHeads), local_head = head_index % (QHeads / KHeads);
    device bfloat *destination =
        queries + (((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride + sequence_row) *
                        (QHeads / KHeads) +
                    local_head) *
                   HeadDim);
    destination[first_index] = first_result;
    destination[second_index] = second_result;
    return;
  }
  splash_store_kv_pair<KHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      page, sequence, params.kv, maxima, head_index, sequence_row, first_result, second_result,
      first_value, second_value, first_index, second_index, lane, simd_group);
}
