/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_histogram_constructor_kernels.cuh"

#include <algorithm>
#include <vector>

namespace Falcata {

namespace {

template <int NUM_PLANES>
struct VectorGradPlanePtrs {
  const int32_t* ptrs[NUM_PLANES];
};

template <int N, bool PREFETCH, bool USE_64BIT_PLANE0, bool HAS_PLANE0, int NUM_PLANES>
__device__ __forceinline__ void ConstructVectorRowBatch8Bit(
    const data_size_t (&idx)[N],
    const VectorGradPlanePtrs<NUM_PLANES>& grad_ptrs,
    const uint8_t* __restrict__ data_ptr,
    const int row_stride,
    const uint32_t col_in_part,
    const uint32_t col_hist_off,
    typename std::conditional<USE_64BIT_PLANE0, uint64_t, int32_t>::type* smem0,
    int32_t* smem_g,
    const uint32_t plane_stride_bins,
    const data_size_t* next_src = nullptr,
    const data_size_t next_step = 0,
    data_size_t* next_idx = nullptr) {
  uint32_t bins[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    bins[j] = static_cast<uint32_t>(
        __ldg(data_ptr + static_cast<size_t>(idx[j]) * row_stride + col_in_part));
  }
  if (PREFETCH) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
      next_idx[j] = __ldg(next_src + j * next_step);
    }
  }
#pragma unroll
  for (int p = 0; p < NUM_PLANES; ++p) {
    int32_t g[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
      g[j] = __ldg(grad_ptrs.ptrs[p] + idx[j]);
    }
    if constexpr (HAS_PLANE0) {
      if (p == 0) {
        auto* dst0 = smem0 + col_hist_off;
#pragma unroll
        for (int j = 0; j < N; ++j) {
          if constexpr (USE_64BIT_PLANE0) {
            atomicAdd_block(reinterpret_cast<unsigned long long*>(dst0 + bins[j]),
                            static_cast<unsigned long long>(UnpackQuantGH32To64(g[j])));
          } else {
            atomicAdd_block(dst0 + bins[j], g[j]);
          }
        }
        continue;
      }
    }
    int32_t* dst_g = smem_g + static_cast<size_t>(p - (HAS_PLANE0 ? 1 : 0)) * plane_stride_bins + col_hist_off;
#pragma unroll
    for (int j = 0; j < N; ++j) {
      atomicAdd_block(dst_g + bins[j], static_cast<int32_t>(static_cast<int16_t>(g[j] >> 16)));
    }
  }
}

template <bool USE_64BIT_PLANE0, bool HAS_PLANE0, int NUM_PLANES>
__global__ void CUDAConstructDiscretizedHistogramDenseVectorBatchedKernel(
    const CUDAHybridPairDescriptor* plane_pair_descs,
    const int total_num_pairs,
    const int base_plane,
    const int pair_base,
    const VectorGradPlanePtrs<NUM_PLANES> grad_ptrs,
    const uint8_t* __restrict__ data,
    const uint32_t* __restrict__ column_hist_offsets,
    const uint32_t* __restrict__ column_hist_offsets_full,
    const int* __restrict__ feature_partition_column_index_offsets,
    const data_size_t num_data,
    const int8_t* __restrict__ is_feature_used_bytree,
    const uint8_t* __restrict__ bin_used,
    const data_size_t min_data_in_leaf,
    const double min_sum_hessian_in_leaf,
    const bool row_batch,
    const data_size_t host_min_rows_per_thread,
    const DenseBlockPrefix block_prefix,
    const int dense_row_stride,
    const uint32_t plane_stride_bins) {
  PdlLaunchDependents();
  unsigned int local_pair = blockIdx.z;
  int block_y = static_cast<int>(blockIdx.y);
  int level_grid_y = static_cast<int>(gridDim.y);
  if (block_prefix.num_pairs > 0) {
    BlockPrefixLookup(block_prefix, &local_pair, &block_y);
    level_grid_y = block_prefix.grid_y;
  }
  const int pair_idx = pair_base + static_cast<int>(local_pair);
  const CUDAHybridPairDescriptor* desc0 = plane_pair_descs + static_cast<size_t>(base_plane) * total_num_pairs + pair_idx;
  if (!desc0->construct_valid) {
    return;
  }
  const CUDALeafSplitsStruct* smaller_struct = desc0->smaller_struct;
  const data_size_t num_data_smaller = smaller_struct->num_data_in_leaf;
  const double sum_hessians_smaller = smaller_struct->sum_of_hessians;
  const CUDALeafSplitsStruct* larger_struct = desc0->larger_struct;
  const bool has_larger = larger_struct->leaf_index >= 0;
  const data_size_t num_data_larger = has_larger ? larger_struct->num_data_in_leaf : 0;
  const double sum_hessians_larger = has_larger ? larger_struct->sum_of_hessians : 0.0;
  if ((num_data_smaller <= min_data_in_leaf || sum_hessians_smaller <= min_sum_hessian_in_leaf) &&
      (num_data_larger <= min_data_in_leaf || sum_hessians_larger <= min_sum_hessian_in_leaf)) {
    return;
  }
  const int dim_y = level_grid_y * static_cast<int>(blockDim.y);
  const data_size_t num_data_per_thread = max((num_data_smaller + dim_y - 1) / dim_y, host_min_rows_per_thread);
  const data_size_t block_start = (static_cast<size_t>(block_y) * blockDim.y) * num_data_per_thread;
  if (block_start >= num_data_smaller) {
    return;
  }

  extern __shared__ __align__(8) unsigned char smem_raw[];
  using SMEM0_T = typename std::conditional<USE_64BIT_PLANE0, uint64_t, int32_t>::type;
  SMEM0_T* smem0 = HAS_PLANE0 ? reinterpret_cast<SMEM0_T*>(smem_raw) : nullptr;
  int32_t* smem_g = HAS_PLANE0
      ? reinterpret_cast<int32_t*>(smem_raw + static_cast<size_t>(plane_stride_bins) * sizeof(SMEM0_T))
      : reinterpret_cast<int32_t*>(smem_raw);

  const unsigned int num_threads_per_block = blockDim.x * blockDim.y;
  const int partition_column_start = feature_partition_column_index_offsets[blockIdx.x];
  const int partition_column_end = feature_partition_column_index_offsets[blockIdx.x + 1];
  const int num_columns_in_partition = partition_column_end - partition_column_start;
  const int row_stride = dense_row_stride > 0 ? dense_row_stride : num_columns_in_partition;
  const uint8_t* data_ptr = data + static_cast<size_t>(partition_column_start) * num_data;
  const uint32_t partition_hist_start = column_hist_offsets_full[blockIdx.x];
  const uint32_t partition_hist_end = column_hist_offsets_full[blockIdx.x + 1];
  const uint32_t num_items_in_partition = partition_hist_end - partition_hist_start;
  const unsigned int thread_idx = threadIdx.x + threadIdx.y * blockDim.x;

  constexpr int kNumGradOnly = NUM_PLANES - (HAS_PLANE0 ? 1 : 0);
  for (unsigned int i = thread_idx; i < num_items_in_partition; i += num_threads_per_block) {
    if (bin_used == nullptr || bin_used[partition_hist_start + i]) {
      if constexpr (HAS_PLANE0) {
        smem0[i] = 0;
      }
#pragma unroll
      for (int gp = 0; gp < kNumGradOnly; ++gp) {
        smem_g[static_cast<size_t>(gp) * plane_stride_bins + i] = 0;
      }
    }
  }
  __syncthreads();

  const data_size_t* data_indices_ref_this_block = smaller_struct->data_indices_in_leaf + block_start;
  const data_size_t block_num_data =
      max(0, min(num_data_smaller - block_start, num_data_per_thread * static_cast<data_size_t>(blockDim.y)));
  const data_size_t num_iteration_total = (block_num_data + blockDim.y - 1) / blockDim.y;
  const data_size_t remainder = block_num_data % blockDim.y;
  const data_size_t num_iteration_this =
      remainder == 0 ? num_iteration_total : num_iteration_total - static_cast<data_size_t>(threadIdx.y >= remainder);
  data_size_t inner_data_index = static_cast<data_size_t>(threadIdx.y);

  const int column_index = static_cast<int>(threadIdx.x) + partition_column_start;
  const unsigned int col2_local = threadIdx.x + blockDim.x;
  const int column_index2 = static_cast<int>(col2_local) + partition_column_start;
  const bool use1 = threadIdx.x < static_cast<unsigned int>(num_columns_in_partition) &&
      (is_feature_used_bytree == nullptr || is_feature_used_bytree[column_index]);
  const bool use2 = col2_local < static_cast<unsigned int>(num_columns_in_partition) &&
      (is_feature_used_bytree == nullptr || is_feature_used_bytree[column_index2]);

  if (row_batch && num_columns_in_partition <= static_cast<int>(blockDim.x)) {
    if (use1) {
      const uint32_t col_hist_off = column_hist_offsets[column_index];
      const data_size_t by = static_cast<data_size_t>(blockDim.y);
      data_size_t i = 0;
      if (i + 8 <= num_iteration_this) {
        data_size_t idx[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
        for (; i + 8 <= num_iteration_this; i += 8) {
          const bool has_next = i + 16 <= num_iteration_this;
          const data_size_t* next_src = data_indices_ref_this_block + inner_data_index + (has_next ? 8 * by : 0);
          data_size_t next_idx[8];
          ConstructVectorRowBatch8Bit<8, true, USE_64BIT_PLANE0, HAS_PLANE0, NUM_PLANES>(
              idx, grad_ptrs, data_ptr, row_stride, threadIdx.x, col_hist_off,
              smem0, smem_g, plane_stride_bins, next_src, has_next ? by : 0, next_idx);
#pragma unroll
          for (int j = 0; j < 8; ++j) idx[j] = next_idx[j];
          inner_data_index += 8 * by;
        }
      }
      if (i + 4 <= num_iteration_this) {
        data_size_t idx[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) idx[j] = __ldg(data_indices_ref_this_block + inner_data_index + j * by);
        ConstructVectorRowBatch8Bit<4, false, USE_64BIT_PLANE0, HAS_PLANE0, NUM_PLANES>(
            idx, grad_ptrs, data_ptr, row_stride, threadIdx.x, col_hist_off,
            smem0, smem_g, plane_stride_bins);
        inner_data_index += 4 * by;
        i += 4;
      }
      for (; i < num_iteration_this; ++i) {
        const data_size_t idx[1] = {__ldg(data_indices_ref_this_block + inner_data_index)};
        ConstructVectorRowBatch8Bit<1, false, USE_64BIT_PLANE0, HAS_PLANE0, NUM_PLANES>(
            idx, grad_ptrs, data_ptr, row_stride, threadIdx.x, col_hist_off,
            smem0, smem_g, plane_stride_bins);
        inner_data_index += by;
      }
    }
  } else if (use1 || use2) {
    const uint32_t col_hist_off1 = column_hist_offsets[use1 ? column_index : column_index2];
    const uint32_t col_hist_off2 = column_hist_offsets[use2 ? column_index2 : column_index];
    for (data_size_t i = 0; i < num_iteration_this; ++i) {
      const data_size_t data_index = __ldg(data_indices_ref_this_block + inner_data_index);
      const uint8_t* row_base = data_ptr + static_cast<size_t>(data_index) * row_stride;
      const uint32_t b1 = use1 ? static_cast<uint32_t>(__ldg(row_base + threadIdx.x)) : 0u;
      const uint32_t b2 = use2 ? static_cast<uint32_t>(__ldg(row_base + col2_local)) : 0u;
#pragma unroll
      for (int p = 0; p < NUM_PLANES; ++p) {
        const int32_t gh = __ldg(grad_ptrs.ptrs[p] + data_index);
        if constexpr (HAS_PLANE0) {
          if (p == 0) {
            if constexpr (USE_64BIT_PLANE0) {
              const unsigned long long gh64 = static_cast<unsigned long long>(UnpackQuantGH32To64(gh));
              if (use1) atomicAdd_block(reinterpret_cast<unsigned long long*>(smem0 + col_hist_off1 + b1), gh64);
              if (use2) atomicAdd_block(reinterpret_cast<unsigned long long*>(smem0 + col_hist_off2 + b2), gh64);
            } else {
              if (use1) atomicAdd_block(smem0 + col_hist_off1 + b1, gh);
              if (use2) atomicAdd_block(smem0 + col_hist_off2 + b2, gh);
            }
            continue;
          }
        }
        const int32_t g32 = static_cast<int32_t>(static_cast<int16_t>(gh >> 16));
        int32_t* dst_g = smem_g + static_cast<size_t>(p - (HAS_PLANE0 ? 1 : 0)) * plane_stride_bins;
        if (use1) atomicAdd_block(dst_g + col_hist_off1 + b1, g32);
        if (use2) atomicAdd_block(dst_g + col_hist_off2 + b2, g32);
      }
      inner_data_index += blockDim.y;
    }
  }

  __syncthreads();
  const bool use_16bit_hist = desc0->smaller_num_bits <= 16;
  if (use_16bit_hist) {
#pragma unroll
    for (int p = 0; p < NUM_PLANES; ++p) {
      const CUDALeafSplitsStruct* st_p =
          plane_pair_descs[static_cast<size_t>(base_plane + p) * total_num_pairs + pair_idx].smaller_struct;
      int32_t* dst32 = reinterpret_cast<int32_t*>(st_p->hist_in_leaf) + partition_hist_start;
      for (unsigned int i = thread_idx; i < num_items_in_partition; i += num_threads_per_block) {
        if (bin_used != nullptr && !bin_used[partition_hist_start + i]) {
          continue;
        }
        if constexpr (HAS_PLANE0) {
          if (p == 0) {
            if constexpr (USE_64BIT_PLANE0) {
              const uint64_t val64 = smem0[i];
              if (val64 == 0) continue;
              const int32_t packed32 = static_cast<int32_t>(
                  (static_cast<uint32_t>(val64 >> 32) << 16) | static_cast<uint32_t>(val64 & 0x0000ffffu));
              atomicAdd(dst32 + i, packed32);
            } else {
              const int32_t val32 = smem0[i];
              if (val32 == 0) continue;
              atomicAdd(dst32 + i, val32);
            }
            continue;
          }
        }
        const int32_t g32 = smem_g[static_cast<size_t>(p - (HAS_PLANE0 ? 1 : 0)) * plane_stride_bins + i];
        if (g32 == 0) continue;
        atomicAdd(dst32 + i, static_cast<int32_t>(static_cast<uint32_t>(g32) << 16));
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < NUM_PLANES; ++p) {
      const CUDALeafSplitsStruct* st_p =
          plane_pair_descs[static_cast<size_t>(base_plane + p) * total_num_pairs + pair_idx].smaller_struct;
      atomic_add_long_t* dst64 = reinterpret_cast<atomic_add_long_t*>(st_p->hist_in_leaf) + partition_hist_start;
      for (unsigned int i = thread_idx; i < num_items_in_partition; i += num_threads_per_block) {
        if (bin_used != nullptr && !bin_used[partition_hist_start + i]) {
          continue;
        }
        if constexpr (HAS_PLANE0) {
          if (p == 0) {
            if constexpr (USE_64BIT_PLANE0) {
              const uint64_t val64 = smem0[i];
              if (val64 == 0) continue;
              atomicAdd(dst64 + i, static_cast<atomic_add_long_t>(val64));
            } else {
              const int32_t val32 = smem0[i];
              if (val32 == 0) continue;
              atomicAdd(dst64 + i, static_cast<atomic_add_long_t>(UnpackQuantGH32To64(val32)));
            }
            continue;
          }
        }
        const int32_t g32 = smem_g[static_cast<size_t>(p - (HAS_PLANE0 ? 1 : 0)) * plane_stride_bins + i];
        if (g32 == 0) continue;
        const uint64_t val64 = static_cast<uint64_t>(static_cast<int64_t>(g32)) << 32;
        atomicAdd(dst64 + i, static_cast<atomic_add_long_t>(val64));
      }
    }
  }
}

}  // namespace

bool CUDAHistogramConstructor::LaunchConstructHistogramBatchedQuantVector8Bit(
    const CUDAHybridPairDescriptor* plane_pair_descs,
    const CUDAHybridPairDescriptor* host_plane0_pair_descs,
    const int num_pairs,
    const int num_targets,
    const int32_t* const* grad_planes,
    const data_size_t max_num_data_in_smaller_leaf) {
  if (!use_quantized_grad_ || device_level_state_ != nullptr || cuda_row_data_ == nullptr ||
      cuda_row_data_->is_sparse() || cuda_row_data_->is_4bit_packed() ||
      cuda_row_data_->bit_type() != 8 || cuda_row_data_->NumLargeBinPartition() != 0 ||
      (use_compact_view_ && compact_is_4bit_) || num_pairs <= 0 || num_targets <= 1) {
    return false;
  }
  const uint32_t max_bins = QuantMaxPartitionBins();
  if (max_bins == 0) {
    return false;
  }
  const uint32_t plane_stride_bins = ((max_bins + 3u) / 4u) * 4u;
  const DeviceLaunchLimits lim = CurrentDeviceLaunchLimits();
  const size_t max_smem = lim.optin_shared_bytes_per_block > 48 * 1024
      ? (lim.optin_shared_bytes_per_block - 1024)
      : lim.shared_bytes_per_block;
  const bool use_q64 = UseQuantShared64();
  const size_t plane0_bytes = static_cast<size_t>(plane_stride_bins) * (use_q64 ? sizeof(uint64_t) : sizeof(int32_t));
  const size_t grad_plane_bytes = static_cast<size_t>(plane_stride_bins) * sizeof(int32_t);
  if (plane0_bytes > max_smem || grad_plane_bytes > max_smem) {
    return false;
  }
  // Compute how many planes fit per pass (up to 4 planes per pass).
  int pass0_max_planes = 1;
  while (pass0_max_planes < 4 &&
         plane0_bytes + static_cast<size_t>(pass0_max_planes) * grad_plane_bytes <= max_smem) {
    ++pass0_max_planes;
  }
  int next_max_planes = 1;
  while (next_max_planes < 4 &&
         static_cast<size_t>(next_max_planes + 1) * grad_plane_bytes <= max_smem) {
    ++next_max_planes;
  }
  // Only engage fused path when at least one pass fuses >= 2 planes (or eliminates 16-bit cap via grad-only int32).
  if (pass0_max_planes < 2 && next_max_planes < 2 && !use_q64) {
    return false;
  }

  int grid_dim_x = 0;
  int grid_dim_y = 0;
  int block_dim_x = 0;
  int block_dim_y = 0;
  const int cap_bins = QuantSharedCapBins();
  CalcConstructHistogramBatchedKernelDim(&grid_dim_x, &grid_dim_y, &block_dim_x, &block_dim_y,
                                         max_num_data_in_smaller_leaf, num_pairs);
  if (use_compact_view_) {
    const int cc = std::max(1, max_num_compact_cols_per_partition_);
    block_dim_x = cc > NUM_THREADS_PER_BLOCK ? (cc + 1) / 2 : cc;
    block_dim_y = std::max(1, BatchedConstructThreads() / block_dim_x);
    block_dim_y = HybridQuantConstructBlockDimY(block_dim_y, cap_bins);
    grid_dim_y = HybridBatchedConstructGridDimYQuant(
      max_num_data_in_smaller_leaf, num_pairs, block_dim_y, min_grid_dim_y_,
      BatchConstructMinRowsPerThread(), BatchConstructSaturationFloor(), cap_bins);
  }
  const dim3 base_grid(grid_dim_x, grid_dim_y, num_pairs);
  const dim3 block_dim(block_dim_x, block_dim_y);
  const int64_t dense_dim_y = static_cast<int64_t>(grid_dim_y) * block_dim_y;
  const data_size_t dense_min_rows_per_thread =
      FalcataPlan::Get().dense_level_row_blocks && num_pairs > 1 && dense_dim_y > 0
      ? DenseLevelRowsPerThreadFloor(max_num_data_in_smaller_leaf, dense_dim_y, BatchConstructMinRowsPerThread())
      : 0;

  struct VecLaunchChunk {
    dim3 grid;
    int pair_base;
    DenseBlockPrefix prefix;
  };
  std::vector<VecLaunchChunk> chunks;
  if (FalcataPlan::Get().dense_block_map && num_pairs > 1 && dense_dim_y > 0 && host_plane0_pair_descs != nullptr) {
    const int64_t max_blocks = std::min(65535, lim.max_grid_dim_y);
    bool fits = true;
    for (int pair_base = 0; pair_base < num_pairs; pair_base += DenseBlockPrefix::kMaxPairs) {
      const int chunk_pairs = std::min(DenseBlockPrefix::kMaxPairs, num_pairs - pair_base);
      VecLaunchChunk chunk{};
      chunk.pair_base = pair_base;
      int64_t total = 0;
      for (int p = 0; p < chunk_pairs; ++p) {
        chunk.prefix.start[p] = static_cast<uint16_t>(std::min<int64_t>(total, 65535));
        const CUDAHybridPairDescriptor& d = host_plane0_pair_descs[pair_base + p];
        const data_size_t n = d.num_data_in_smaller_leaf;
        if (!d.construct_valid || n <= 0) {
          continue;
        }
        const int64_t rows_per_thread = std::max<int64_t>((static_cast<int64_t>(n) + dense_dim_y - 1) / dense_dim_y,
                                                          dense_min_rows_per_thread);
        const int64_t block_rows = static_cast<int64_t>(block_dim_y) * rows_per_thread;
        total += std::min<int64_t>(grid_dim_y, (static_cast<int64_t>(n) + block_rows - 1) / block_rows);
      }
      chunk.prefix.start[chunk_pairs] = static_cast<uint16_t>(std::min<int64_t>(total, 65535));
      if (total > max_blocks) {
        fits = false;
        break;
      }
      if (total == 0) {
        continue;
      }
      chunk.prefix.num_pairs = chunk_pairs;
      chunk.prefix.grid_y = grid_dim_y;
      chunk.grid = dim3(base_grid.x, static_cast<unsigned int>(total), 1);
      chunks.push_back(chunk);
    }
    if (!fits) {
      chunks.clear();
    }
  }
  if (chunks.empty()) {
    chunks.push_back(VecLaunchChunk{base_grid, 0, DenseBlockPrefix{}});
  }

  const uint8_t* data_ptr = use_compact_view_ ? NibbleViewData() : RowMajorBin<uint8_t>();
  const uint32_t* col_offsets = use_compact_view_
      ? compact_column_hist_offsets_.RawData()
      : cuda_row_data_->cuda_column_hist_offsets();
  const uint32_t* part_hist_offsets = cuda_row_data_->cuda_partition_hist_offsets();
  const int* part_col_offsets = use_compact_view_
      ? compact_feature_partition_column_index_offsets_.RawData()
      : cuda_row_data_->cuda_feature_partition_column_index_offsets();
  const int8_t* feat_used = (!use_compact_view_ && any_feature_unused_bytree_) ? column_used_bytree_device() : nullptr;
  const uint8_t* bin_used = (!use_compact_view_ && any_feature_unused_bytree_)
      ? cuda_bin_used_bytree_.RawDataReadOnly()
      : nullptr;
  const int row_stride = use_compact_view_ ? 0 : cuda_row_data_->dense_row_stride();
  const bool row_batch = FalcataPlan::Get().row_batch;

  auto launch_pass = [&](auto use_q64_tag, auto has_p0_tag, auto nplanes_tag, const int base_plane, const size_t smem) {
    constexpr bool kQ64 = decltype(use_q64_tag)::value;
    constexpr bool kHasP0 = decltype(has_p0_tag)::value;
    constexpr int kNP = decltype(nplanes_tag)::value;
    VectorGradPlanePtrs<kNP> gp{};
    for (int p = 0; p < kNP; ++p) {
      gp.ptrs[p] = grad_planes[base_plane + p];
    }
    auto* kfn = &CUDAConstructDiscretizedHistogramDenseVectorBatchedKernel<kQ64, kHasP0, kNP>;
    if (smem > 48 * 1024) {
      EnsureKernelMaxDynamicSharedMemory(reinterpret_cast<const void*>(kfn), smem);
    }
    for (const VecLaunchChunk& ch : chunks) {
      kfn<<<ch.grid, block_dim, smem, cuda_stream_>>>(
          plane_pair_descs, num_pairs, base_plane, ch.pair_base, gp,
          data_ptr, col_offsets, part_hist_offsets, part_col_offsets,
          num_data_, feat_used, bin_used,
          static_cast<data_size_t>(min_data_in_leaf_), min_sum_hessian_in_leaf_,
          row_batch, dense_min_rows_per_thread, ch.prefix, row_stride, plane_stride_bins);
    }
  };

  DiagConstructKernel(use_q64 ? "vector_fused_smem64" : "vector_fused_smem32");
  int t = 0;
  while (t < num_targets) {
    if (t == 0) {
      const int np = std::min(pass0_max_planes, num_targets);
      const size_t smem = plane0_bytes + static_cast<size_t>(np - 1) * grad_plane_bytes;
      if (use_q64) {
        if (np == 4) launch_pass(std::true_type{}, std::true_type{}, std::integral_constant<int, 4>{}, 0, smem);
        else if (np == 3) launch_pass(std::true_type{}, std::true_type{}, std::integral_constant<int, 3>{}, 0, smem);
        else if (np == 2) launch_pass(std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{}, 0, smem);
        else launch_pass(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{}, 0, smem);
      } else {
        if (np == 4) launch_pass(std::false_type{}, std::true_type{}, std::integral_constant<int, 4>{}, 0, smem);
        else if (np == 3) launch_pass(std::false_type{}, std::true_type{}, std::integral_constant<int, 3>{}, 0, smem);
        else if (np == 2) launch_pass(std::false_type{}, std::true_type{}, std::integral_constant<int, 2>{}, 0, smem);
        else launch_pass(std::false_type{}, std::true_type{}, std::integral_constant<int, 1>{}, 0, smem);
      }
      t += np;
    } else {
      const int np = std::min(next_max_planes, num_targets - t);
      const size_t smem = static_cast<size_t>(np) * grad_plane_bytes;
      if (np == 4) launch_pass(std::false_type{}, std::false_type{}, std::integral_constant<int, 4>{}, t, smem);
      else if (np == 3) launch_pass(std::false_type{}, std::false_type{}, std::integral_constant<int, 3>{}, t, smem);
      else if (np == 2) launch_pass(std::false_type{}, std::false_type{}, std::integral_constant<int, 2>{}, t, smem);
      else launch_pass(std::false_type{}, std::false_type{}, std::integral_constant<int, 1>{}, t, smem);
      t += np;
    }
  }
  CUDASUCCESS_OR_FATAL(cudaPeekAtLastError());
  return true;
}

template void CUDAHistogramConstructor::LaunchConstructHistogramBatchedQuantInner0<uint8_t>(const CUDAHybridPairDescriptor*, const int, const data_size_t, const data_size_t*);

template bool TryEnsureQuantDenseDynSharedMemoryForBin<uint8_t>(size_t);

}  // namespace Falcata

#endif  // USE_CUDA
