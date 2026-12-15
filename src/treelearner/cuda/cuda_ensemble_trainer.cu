/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifdef USE_CUDA

#include "cuda_ensemble_trainer.hpp"

#include <Falcata/cuda/cuda_algorithms.hpp>
#include <Falcata/cuda/cuda_utils.hu>
#include <Falcata/falcata_plan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace Falcata {

namespace {

constexpr int kEnsembleBlock = 256;
constexpr int kEnsembleMinMaxChunk = ObjectiveFunction::CUDAPrecomputedGradMinMax::kBlockSize;  // 1024
constexpr int kEnsembleMinMaxRowsPerThread = kEnsembleMinMaxChunk / kEnsembleBlock;  // 4
constexpr bool kEnsembleLeanScoreIsFloat = std::is_same<score_t, float>::value;

__device__ const double kEnsembleLeanExp2Table[64] = {
  0x1.0000000000000p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0,
  0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0, 0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0,
  0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
  0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
  0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0, 0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0,
  0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
  0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0,
  0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0, 0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
  0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
  0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
  0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0, 0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0,
  0x1.9c49182a3f090p+0, 0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
  0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0,
  0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0, 0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
  0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
  0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e4540p+0, 0x1.fa7c1819e90d8p+0
};

__device__ __forceinline__ float EnsLeanApproxFloat(const double v) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  if (biased <= 1023 - 127) return 0.0f;
  if (biased >= 1023 + 128) return (bits >> 63) ? -INFINITY : INFINITY;
  const unsigned int sign = static_cast<unsigned int>(bits >> 63) << 31;
  const unsigned int fbits = sign | (static_cast<unsigned int>(biased - 1023 + 127) << 23) |
                             static_cast<unsigned int>((bits >> 29) & 0x7fffffu);
  return __int_as_float(static_cast<int>(fbits));
}

__device__ __forceinline__ double EnsLeanFloatToDouble(const float f) {
  const unsigned int fbits = static_cast<unsigned int>(__float_as_int(f));
  const unsigned long long sign = static_cast<unsigned long long>(fbits >> 31) << 63;  // NOLINT(runtime/int)
  if ((fbits & 0x7fffffffu) == 0u) {
    return __longlong_as_double(static_cast<long long>(sign));  // NOLINT(runtime/int)
  }
  const unsigned long long biased = ((fbits >> 23) & 0xffu) - 127u + 1023u;  // NOLINT(runtime/int)
  return __longlong_as_double(static_cast<long long>(  // NOLINT(runtime/int)
      sign | (biased << 52) | (static_cast<unsigned long long>(fbits & 0x7fffffu) << 29)));  // NOLINT(runtime/int)
}

__device__ __forceinline__ bool EnsLeanFloatToDoubleChecked(const float f, double* out) {
  const unsigned int fbits = static_cast<unsigned int>(__float_as_int(f));
  const unsigned int exp = (fbits >> 23) & 0xffu;
  const unsigned long long sign = static_cast<unsigned long long>(fbits >> 31) << 63;  // NOLINT(runtime/int)
  if (exp == 0u) {
    if ((fbits & 0x7fffffu) != 0u) return false;
    *out = __longlong_as_double(static_cast<long long>(sign));  // NOLINT(runtime/int)
    return true;
  }
  if (exp == 0xffu) return false;
  const unsigned long long biased = static_cast<unsigned long long>(exp) + (1023u - 127u);  // NOLINT(runtime/int)
  *out = __longlong_as_double(static_cast<long long>(  // NOLINT(runtime/int)
      sign | (biased << 52) | (static_cast<unsigned long long>(fbits & 0x7fffffu) << 29)));  // NOLINT(runtime/int)
  return true;
}

__device__ __forceinline__ bool EnsLeanWideNormal(const double v) {
  const int biased = static_cast<int>((static_cast<unsigned long long>(__double_as_longlong(v)) >> 52) & 0x7ffu);  // NOLINT(runtime/int)
  return biased >= 64 && biased <= 2047 - 64;
}

__device__ __forceinline__ bool EnsLeanSettledFloat(const double v, const float margin_ulps, float* out) {
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));  // NOLINT(runtime/int)
  const int biased = static_cast<int>((bits >> 52) & 0x7ffu);
  const int low = static_cast<int>(bits & ((1ull << 29) - 1));
  const int dist = low >= (1 << 28) ? low - (1 << 28) : (1 << 28) - low;
  if (biased < 1023 - 125 || biased > 1023 + 126 || !(margin_ulps < static_cast<float>(1 << 27)) ||
      dist <= static_cast<int>(margin_ulps) + 1) {
    return false;
  }
  const unsigned long long magnitude = (bits & 0x7fffffffffffffffull) + (1ull << 28);  // NOLINT(runtime/int)
  const unsigned int fbits = static_cast<unsigned int>(bits >> 63) << 31 |
                             (static_cast<unsigned int>(magnitude >> 29) - (static_cast<unsigned int>(1023 - 127) << 23));
  *out = __int_as_float(static_cast<int>(fbits));
  return true;
}

__device__ __forceinline__ double EnsLeanExp(const double x) {
  const float kf = rintf(EnsLeanApproxFloat(x) * 92.3324826168936f);  // 64 / ln2
  const int k = static_cast<int>(kf);
  const double kd = EnsLeanFloatToDouble(kf);
  double r = fma(-kd, 0x1.62e42fefa39efp-7, x);
  r = fma(-kd, 0x1.abc9e3b39803fp-62, r);
  const float rf = EnsLeanApproxFloat(r);
  float t = 1.38888888888888889e-03f;
  t = fmaf(t, rf, 8.33333333333333333e-03f);
  t = fmaf(t, rf, 4.16666666666666667e-02f);
  t = fmaf(t, rf, 1.66666666666666667e-01f);
  double p = fma(EnsLeanFloatToDouble(t), r, 0.5);
  p = fma(p, r, 1.0);
  p = fma(p, r, 1.0);
  const double scaled = p * kEnsembleLeanExp2Table[k & 63];
  return __longlong_as_double(__double_as_longlong(scaled) + (static_cast<long long>(k >> 6) << 52));  // NOLINT(runtime/int)
}

__device__ __forceinline__ bool EnsembleBinaryLean(
    const double score, const bool is_pos, const double sigmoid,
    const bool use_lw, const double lw, const bool use_dw, const double dw,
    float* out_g, float* out_h) {
  const double ls = is_pos ? sigmoid : -sigmoid;
  const double x = ls * score;
  const unsigned long long x_mag =
      static_cast<unsigned long long>(__double_as_longlong(x)) & 0x7fffffffffffffffull;  // NOLINT(runtime/int)
  if (!(x_mag <= 0x4054000000000000ull)) {
    return false;
  }
  const double e = EnsLeanExp(x);
  const double d = 1.0 + e;
  const double inv0 = EnsLeanFloatToDouble(__frcp_rn(EnsLeanApproxFloat(d)));
  const double num = -ls;
  const double q0 = num * inv0;
  const double q = fma(fma(-d, q0, num), inv0, q0);
  const double a = fabs(q);
  const double gap = sigmoid - a;
  double g = q;
  double h = a * gap;
  if (use_lw) {
    if (!EnsLeanWideNormal(g) || !EnsLeanWideNormal(h)) return false;
    g *= lw;
    h *= lw;
  }
  if (use_dw) {
    if (!EnsLeanWideNormal(g) || !EnsLeanWideNormal(h)) return false;
    g *= dw;
    h *= dw;
  }
  const float gap_f = EnsLeanApproxFloat(gap);
  if (!(gap_f > 0.0f)) return false;
  const float ratio = EnsLeanApproxFloat(sigmoid) / gap_f;
  float g_out = 0.0f;
  float h_out = 0.0f;
  if (!EnsLeanSettledFloat(g, 2048.0f + 16.0f, &g_out) ||
      !EnsLeanSettledFloat(h, 1.03f * 2048.0f * ratio + 32.0f, &h_out)) {
    return false;
  }
  *out_g = g_out;
  *out_h = h_out;
  return true;
}

__device__ __forceinline__ bool EnsembleCrossEntropyLean(
    const double score, const label_t label, const bool use_dw, const double dw,
    float* out_g, float* out_h) {
  if (!(score > -37.0 && score <= 80.0)) return false;
  double y = 0.0;
  double om_y = 0.0;
  if (!EnsLeanFloatToDoubleChecked(static_cast<float>(label), &y) ||
      !EnsLeanFloatToDoubleChecked(static_cast<float>(1.0f - label), &om_y)) {
    return false;
  }
  const double e = EnsLeanExp(-score);
  const double d = 1.0 + e;
  const double inv0 = EnsLeanFloatToDouble(__frcp_rn(EnsLeanApproxFloat(d)));
  const double inv_d = fma(fma(-d, inv0, 1.0), inv0, inv0);
  double g = fma(-y, e, om_y) * inv_d;
  double h = (e * inv_d) * inv_d;
  if (use_dw) {
    if (!EnsLeanWideNormal(g) || !EnsLeanWideNormal(h)) return false;
    g *= dw;
    h *= dw;
  }
  const float g_abs = fabsf(EnsLeanApproxFloat(g));
  if (!(g_abs > 1.0e-5f)) return false;
  const float w_scale = use_dw ? fabsf(EnsLeanApproxFloat(dw)) : 1.0f;
  if (use_dw && !(w_scale > 0.0f && isfinite(w_scale))) return false;
  const float g_margin = 512.0f * (w_scale / g_abs) + 2048.0f + 64.0f;
  const float h_margin = 4096.0f + 64.0f;
  float g_out = 0.0f;
  float h_out = 0.0f;
  if (!EnsLeanSettledFloat(g, g_margin, &g_out) || !EnsLeanSettledFloat(h, h_margin, &h_out)) {
    return false;
  }
  *out_g = g_out;
  *out_h = h_out;
  return true;
}

__device__ __forceinline__ void EnsembleReduceChunk256MinMax(
    score_t g_min, score_t g_max, score_t h_min, score_t h_max,
    score_t* out_minmax_4blocks, const int num_chunks, const int chunk) {
  constexpr int kNumWarps = kEnsembleBlock / WARPSIZE;  // 8
  __shared__ score_t s_gmin[kNumWarps];
  __shared__ score_t s_gmax[kNumWarps];
  __shared__ score_t s_hmin[kNumWarps];
  __shared__ score_t s_hmax[kNumWarps];
  const uint32_t lane = threadIdx.x % WARPSIZE;
  const uint32_t warp_id = threadIdx.x / WARPSIZE;
  g_min = ShuffleReduceMinWarp<score_t>(g_min, WARPSIZE);
  g_max = ShuffleReduceMaxWarp<score_t>(g_max, WARPSIZE);
  h_min = ShuffleReduceMinWarp<score_t>(h_min, WARPSIZE);
  h_max = ShuffleReduceMaxWarp<score_t>(h_max, WARPSIZE);
  if (lane == 0) {
    s_gmin[warp_id] = g_min;
    s_gmax[warp_id] = g_max;
    s_hmin[warp_id] = h_min;
    s_hmax[warp_id] = h_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    g_min = lane < kNumWarps ? s_gmin[lane] : s_gmin[0];
    g_max = lane < kNumWarps ? s_gmax[lane] : s_gmax[0];
    h_min = lane < kNumWarps ? s_hmin[lane] : s_hmin[0];
    h_max = lane < kNumWarps ? s_hmax[lane] : s_hmax[0];
    for (int off = kNumWarps / 2; off > 0; off >>= 1) {
      g_min = SelectMin(g_min, __shfl_down_sync(0xffffffffu, g_min, off));
      g_max = SelectMax(g_max, __shfl_down_sync(0xffffffffu, g_max, off));
      h_min = SelectMin(h_min, __shfl_down_sync(0xffffffffu, h_min, off));
      h_max = SelectMax(h_max, __shfl_down_sync(0xffffffffu, h_max, off));
    }
    if (lane == 0) {
      out_minmax_4blocks[chunk] = g_min;
      out_minmax_4blocks[num_chunks + chunk] = g_max;
      out_minmax_4blocks[2 * num_chunks + chunk] = h_min;
      out_minmax_4blocks[3 * num_chunks + chunk] = h_max;
    }
  }
}

__global__ void EnsembleFillDoubleKernel(double* out, const double val, const data_size_t n) {
  const data_size_t idx = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = val;
  }
}

__global__ void EnsembleGatherDoubleKernel(const double* __restrict__ src,
                                           const data_size_t* __restrict__ indices,
                                           const data_size_t n,
                                           double* __restrict__ out) {
  const data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos < n) {
    out[pos] = src[indices[pos]];
  }
}

template <bool WRITE_HESS, bool FUSE_MINMAX>
__global__ void EnsembleRegressionL2GradKernel(
    const double* __restrict__ scores,
    const double const_score,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const data_size_t num_data,
    score_t* __restrict__ out_grads,
    score_t* __restrict__ out_hess,
    score_t* __restrict__ out_minmax_4blocks,
    const int num_chunks) {
  constexpr int kRows = FUSE_MINMAX ? kEnsembleMinMaxRowsPerThread : 1;
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t base = static_cast<data_size_t>(chunk) * (FUSE_MINMAX ? kEnsembleMinMaxChunk : kEnsembleBlock);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const data_size_t idx = base + static_cast<data_size_t>(r * kEnsembleBlock + threadIdx.x);
    if (idx < num_data) {
      const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
      const data_size_t src = excluded ? first_active_row : idx;
      const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
      const double s_val = (scores != nullptr) ? scores[src] : const_score;
      score_t g_val;
      score_t h_val;
      if (data_weights != nullptr) {
        const double dw = static_cast<double>(data_weights[src]);
        g_val = static_cast<score_t>((s_val - static_cast<double>(labels[src])) * dw);
        h_val = static_cast<score_t>(dw);
      } else {
        g_val = static_cast<score_t>(s_val - static_cast<double>(labels[src]));
        h_val = static_cast<score_t>(1.0f);
      }
      if (mult > 1u) {
        const float mf = static_cast<float>(mult);
        g_val = static_cast<score_t>(g_val * mf);
        h_val = static_cast<score_t>(h_val * mf);
      }
      out_grads[idx] = g_val;
      if constexpr (WRITE_HESS) {
        out_hess[idx] = h_val;
      }
      if constexpr (FUSE_MINMAX) {
        g_min = SelectMin(g_min, g_val);
        g_max = SelectMax(g_max, g_val);
        h_min = SelectMin(h_min, h_val);
        h_max = SelectMax(h_max, h_val);
      }
    }
  }
  if constexpr (FUSE_MINMAX) {
    EnsembleReduceChunk256MinMax(g_min, g_max, h_min, h_max, out_minmax_4blocks, num_chunks, chunk);
  }
}

__device__ __forceinline__ void EnsembleFocalGradHess(
    const double score, const int label, const double sigmoid, const double gamma,
    double* out_g, double* out_h) {
  const double x = static_cast<double>(label) * sigmoid * score;
  double pt, qt, log_pt;
  if (x >= 0.0) {
    const double emx = exp(-x);
    const double inv = 1.0 / (1.0 + emx);
    pt = inv;
    qt = emx * inv;
    log_pt = -log1p(emx);
  } else {
    const double ex = exp(x);
    const double inv = 1.0 / (1.0 + ex);
    pt = ex * inv;
    qt = inv;
    log_pt = x - log1p(ex);
  }
  const double qg = (gamma == 1.0) ? qt : (gamma == 2.0 ? qt * qt : pow(qt, gamma));
  *out_g = static_cast<double>(label) * sigmoid * qg * (gamma * pt * log_pt - qt);
  const double h_exact = sigmoid * sigmoid * pt * qg *
      (gamma * (qt - gamma * pt) * log_pt + (2.0 * gamma + 1.0) * qt);
  const double h_gn = sigmoid * sigmoid * pt * qg * qt;
  *out_h = (h_exact > h_gn) ? h_exact : h_gn;
}

template <bool USE_FOCAL, bool FUSE_MINMAX>
__global__ void EnsembleBinaryGradKernel(
    const double* __restrict__ scores,
    const double const_score,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const double sigmoid,
    const double label_w_neg,
    const double label_w_pos,
    const double focal_gamma,
    const data_size_t num_data,
    score_t* __restrict__ out_grads,
    score_t* __restrict__ out_hess,
    const bool use_lean,
    score_t* __restrict__ out_minmax_4blocks,
    const int num_chunks) {
  constexpr int kRows = FUSE_MINMAX ? kEnsembleMinMaxRowsPerThread : 1;
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t base = static_cast<data_size_t>(chunk) * (FUSE_MINMAX ? kEnsembleMinMaxChunk : kEnsembleBlock);
  const bool use_lw = (label_w_neg != 1.0 || label_w_pos != 1.0);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const data_size_t idx = base + static_cast<data_size_t>(r * kEnsembleBlock + threadIdx.x);
    if (idx < num_data) {
      const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
      const data_size_t src = excluded ? first_active_row : idx;
      const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
      const int is_pos = (labels[src] > 0) ? 1 : 0;
      const int label = is_pos ? 1 : -1;
      const double lw = is_pos ? label_w_pos : label_w_neg;
      const double s_val = (scores != nullptr) ? scores[src] : const_score;

      score_t g_val;
      score_t h_val;
      if constexpr (USE_FOCAL) {
        double g = 0.0;
        double h = 0.0;
        EnsembleFocalGradHess(s_val, label, sigmoid, focal_gamma, &g, &h);
        double w = use_lw ? lw : 1.0;
        if (data_weights != nullptr) {
          w *= static_cast<double>(data_weights[src]);
        }
        g_val = static_cast<score_t>(g * w);
        h_val = static_cast<score_t>(h * w);
      } else {
        const bool use_dw = (data_weights != nullptr);
        const double dw = use_dw ? static_cast<double>(data_weights[src]) : 1.0;
        float g_lean = 0.0f;
        float h_lean = 0.0f;
        if (kEnsembleLeanScoreIsFloat && use_lean &&
            EnsembleBinaryLean(s_val, is_pos != 0, sigmoid, use_lw, lw, use_dw, dw, &g_lean, &h_lean)) {
          g_val = static_cast<score_t>(g_lean);
          h_val = static_cast<score_t>(h_lean);
        } else {
          const double response = -label * sigmoid / (1.0f + exp(label * sigmoid * s_val));
          const double abs_response = fabs(response);
          if (!use_dw) {
            if (use_lw) {
              g_val = static_cast<score_t>(response * lw);
              h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response) * lw);
            } else {
              g_val = static_cast<score_t>(response);
              h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response));
            }
          } else {
            if (use_lw) {
              g_val = static_cast<score_t>(response * lw * dw);
              h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response) * lw * dw);
            } else {
              g_val = static_cast<score_t>(response * dw);
              h_val = static_cast<score_t>(abs_response * (sigmoid - abs_response) * dw);
            }
          }
        }
      }
      if (mult > 1u) {
        const float mf = static_cast<float>(mult);
        g_val = static_cast<score_t>(g_val * mf);
        h_val = static_cast<score_t>(h_val * mf);
      }
      out_grads[idx] = g_val;
      out_hess[idx] = h_val;
      if constexpr (FUSE_MINMAX) {
        g_min = SelectMin(g_min, g_val);
        g_max = SelectMax(g_max, g_val);
        h_min = SelectMin(h_min, h_val);
        h_max = SelectMax(h_max, h_val);
      }
    }
  }
  if constexpr (FUSE_MINMAX) {
    EnsembleReduceChunk256MinMax(g_min, g_max, h_min, h_max, out_minmax_4blocks, num_chunks, chunk);
  }
}

template <bool FUSE_MINMAX>
__global__ void EnsembleCrossEntropyGradKernel(
    const double* __restrict__ scores,
    const double const_score,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const data_size_t first_active_row,
    const data_size_t num_data,
    score_t* __restrict__ out_grads,
    score_t* __restrict__ out_hess,
    const bool use_lean,
    score_t* __restrict__ out_minmax_4blocks,
    const int num_chunks) {
  constexpr int kRows = FUSE_MINMAX ? kEnsembleMinMaxRowsPerThread : 1;
  const int chunk = static_cast<int>(blockIdx.x);
  const data_size_t base = static_cast<data_size_t>(chunk) * (FUSE_MINMAX ? kEnsembleMinMaxChunk : kEnsembleBlock);
  score_t g_min = kMaxScore;
  score_t g_max = kMinScore;
  score_t h_min = kMaxScore;
  score_t h_max = kMinScore;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const data_size_t idx = base + static_cast<data_size_t>(r * kEnsembleBlock + threadIdx.x);
    if (idx < num_data) {
      const bool excluded = (row_mult != nullptr && row_mult[idx] == 0u);
      const data_size_t src = excluded ? first_active_row : idx;
      const uint8_t mult = (row_mult != nullptr) ? row_mult[src] : 1u;
      const label_t y_lbl = labels[src];
      const double s_val = (scores != nullptr) ? scores[src] : const_score;
      const bool use_dw = (data_weights != nullptr);
      const double dw = use_dw ? static_cast<double>(data_weights[src]) : 1.0;
      score_t g_val;
      score_t h_val;
      float g_lean = 0.0f;
      float h_lean = 0.0f;
      if (kEnsembleLeanScoreIsFloat && use_lean &&
          EnsembleCrossEntropyLean(s_val, y_lbl, use_dw, dw, &g_lean, &h_lean)) {
        g_val = static_cast<score_t>(g_lean);
        h_val = static_cast<score_t>(h_lean);
      } else {
        double g = 0.0;
        double h = 0.0;
        if (s_val > -37.0) {
          const double exp_tmp = exp(-s_val);
          const double denom = 1.0 + exp_tmp;
          g = (static_cast<double>(1.0f - y_lbl) - static_cast<double>(y_lbl) * exp_tmp) / denom;
          h = exp_tmp / (denom * denom);
        } else {
          const double exp_tmp = exp(s_val);
          g = exp_tmp - static_cast<double>(y_lbl);
          h = exp_tmp;
        }
        if (use_dw) {
          g *= dw;
          h *= dw;
        }
        g_val = static_cast<score_t>(g);
        h_val = static_cast<score_t>(h);
      }
      if (mult > 1u) {
        const float mf = static_cast<float>(mult);
        g_val = static_cast<score_t>(g_val * mf);
        h_val = static_cast<score_t>(h_val * mf);
      }
      out_grads[idx] = g_val;
      out_hess[idx] = h_val;
      if constexpr (FUSE_MINMAX) {
        g_min = SelectMin(g_min, g_val);
        g_max = SelectMax(g_max, g_val);
        h_min = SelectMin(h_min, h_val);
        h_max = SelectMax(h_max, h_val);
      }
    }
  }
  if constexpr (FUSE_MINMAX) {
    EnsembleReduceChunk256MinMax(g_min, g_max, h_min, h_max, out_minmax_4blocks, num_chunks, chunk);
  }
}

__global__ void EnsembleValidLossSumKernel(
    const double* __restrict__ scores,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const data_size_t* __restrict__ valid_indices,
    const data_size_t num_valid,
    const int metric_kind,
    const double sigmoid,
    const double focal_gamma,
    const double focal_alpha,
    double* __restrict__ out_sum_loss) {
  __shared__ double s_sum[kEnsembleBlock / 32];
  double acc = 0.0;
  for (data_size_t pos = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pos < num_valid;
       pos += static_cast<data_size_t>(gridDim.x) * blockDim.x) {
    const data_size_t row = valid_indices[pos];
    const double w = (data_weights != nullptr) ? static_cast<double>(data_weights[row]) : 1.0;
    const double s = scores[row];
    if (metric_kind == static_cast<int>(EnsembleValidMetricKind::kBinaryLogloss)) {
      const bool is_pos = (labels[row] > 0);
      const double prob = 1.0 / (1.0 + exp(-sigmoid * s));
      const double pt = is_pos ? prob : (1.0 - prob);
      const double pt_safe = (pt > static_cast<double>(kEpsilon)) ? pt : static_cast<double>(kEpsilon);
      acc += w * (-log(pt_safe));
    } else if (metric_kind == static_cast<int>(EnsembleValidMetricKind::kBinaryFocal)) {
      const bool is_pos = (labels[row] > 0);
      const double prob = 1.0 / (1.0 + exp(-sigmoid * s));
      const double pt = is_pos ? prob : (1.0 - prob);
      const double qt = 1.0 - pt;
      const double pt_safe = (pt > static_cast<double>(kEpsilon)) ? pt : static_cast<double>(kEpsilon);
      const double mod = (focal_gamma == 0.0) ? 1.0 :
                         (focal_gamma == 1.0 ? qt : (focal_gamma == 2.0 ? qt * qt : pow(qt, focal_gamma)));
      const double alpha_w = (focal_alpha >= 0.0) ? (is_pos ? focal_alpha : (1.0 - focal_alpha)) : 1.0;
      acc += w * (-alpha_w * mod * log(pt_safe));
    } else if (metric_kind == static_cast<int>(EnsembleValidMetricKind::kCrossEntropy)) {
      const double prob = 1.0 / (1.0 + exp(-s));
      const double log_eps = 1.0e-12;
      const double y = static_cast<double>(labels[row]);
      const double a = y * log((prob > log_eps) ? prob : log_eps);
      const double b = static_cast<double>(1.0f - labels[row]) *
                       log(((1.0 - prob) > log_eps) ? (1.0 - prob) : log_eps);
      acc += w * (-(a + b));
    } else {
      const double diff = s - static_cast<double>(labels[row]);
      acc += w * diff * diff;
    }
  }
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    s_sum[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    double v = (lane < (kEnsembleBlock / 32)) ? s_sum[lane] : 0.0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      atomicAdd(out_sum_loss, v);
    }
  }
}

}  // namespace

__global__ void EnsembleAddScalarDoubleKernel(double* out, double delta, data_size_t n) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] += delta;
  }
}

__global__ void EnsembleScaleDoubleKernel(double* out, double scale, data_size_t n) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = (scale == 0.0) ? 0.0 : (out[i] * scale);
  }
}

void EnsembleLaunchFillDouble(double* out, const double val, const data_size_t n, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleFillDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, val, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchAddScalarDouble(double* out, const double delta, const data_size_t n, cudaStream_t stream) {
  if (n <= 0 || delta == 0.0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleAddScalarDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, delta, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchScaleDouble(double* out, const double scale, const data_size_t n, cudaStream_t stream) {
  if (n <= 0 || scale == 1.0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleScaleDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(out, scale, n);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchGatherDouble(const double* src, const data_size_t* indices, const data_size_t n,
                                double* out, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int blocks = CUDABlockCount(n, kEnsembleBlock);
  EnsembleGatherDoubleKernel<<<blocks, kEnsembleBlock, 0, stream>>>(src, indices, n, out);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchRegressionL2Gradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row, const data_size_t num_data,
    score_t* out_grads, score_t* out_hess, const bool write_hess, cudaStream_t stream,
    const double const_score, score_t* out_minmax_4blocks) {
  if (num_data <= 0) {
    return;
  }
  if (out_minmax_4blocks != nullptr) {
    const int num_chunks = CUDABlockCount(num_data, kEnsembleMinMaxChunk);
    if (write_hess) {
      EnsembleRegressionL2GradKernel<true, true><<<num_chunks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row, num_data,
          out_grads, out_hess, out_minmax_4blocks, num_chunks);
    } else {
      EnsembleRegressionL2GradKernel<false, true><<<num_chunks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row, num_data,
          out_grads, out_hess, out_minmax_4blocks, num_chunks);
    }
  } else {
    const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
    if (write_hess) {
      EnsembleRegressionL2GradKernel<true, false><<<blocks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row, num_data,
          out_grads, out_hess, nullptr, 0);
    } else {
      EnsembleRegressionL2GradKernel<false, false><<<blocks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row, num_data,
          out_grads, out_hess, nullptr, 0);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchBinaryGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row,
    const double sigmoid, const double label_w_neg, const double label_w_pos, const double focal_gamma,
    const data_size_t num_data, score_t* out_grads, score_t* out_hess, cudaStream_t stream,
    const double const_score, score_t* out_minmax_4blocks) {
  if (num_data <= 0) {
    return;
  }
  const bool use_lean = FalcataPlan::Get().gradient_fp64_lean;
  if (out_minmax_4blocks != nullptr) {
    const int num_chunks = CUDABlockCount(num_data, kEnsembleMinMaxChunk);
    if (focal_gamma > 0.0) {
      EnsembleBinaryGradKernel<true, true><<<num_chunks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row,
          sigmoid, label_w_neg, label_w_pos, focal_gamma, num_data, out_grads, out_hess,
          use_lean, out_minmax_4blocks, num_chunks);
    } else {
      EnsembleBinaryGradKernel<false, true><<<num_chunks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row,
          sigmoid, label_w_neg, label_w_pos, 0.0, num_data, out_grads, out_hess,
          use_lean, out_minmax_4blocks, num_chunks);
    }
  } else {
    const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
    if (focal_gamma > 0.0) {
      EnsembleBinaryGradKernel<true, false><<<blocks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row,
          sigmoid, label_w_neg, label_w_pos, focal_gamma, num_data, out_grads, out_hess,
          use_lean, nullptr, 0);
    } else {
      EnsembleBinaryGradKernel<false, false><<<blocks, kEnsembleBlock, 0, stream>>>(
          scores, const_score, labels, data_weights, row_mult, first_active_row,
          sigmoid, label_w_neg, label_w_pos, 0.0, num_data, out_grads, out_hess,
          use_lean, nullptr, 0);
    }
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchCrossEntropyGradients(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const uint8_t* row_mult, const data_size_t first_active_row,
    const data_size_t num_data, score_t* out_grads, score_t* out_hess, cudaStream_t stream,
    const double const_score, score_t* out_minmax_4blocks) {
  if (num_data <= 0) {
    return;
  }
  const bool use_lean = FalcataPlan::Get().gradient_fp64_lean;
  if (out_minmax_4blocks != nullptr) {
    const int num_chunks = CUDABlockCount(num_data, kEnsembleMinMaxChunk);
    EnsembleCrossEntropyGradKernel<true><<<num_chunks, kEnsembleBlock, 0, stream>>>(
        scores, const_score, labels, data_weights, row_mult, first_active_row,
        num_data, out_grads, out_hess, use_lean, out_minmax_4blocks, num_chunks);
  } else {
    const int blocks = CUDABlockCount(num_data, kEnsembleBlock);
    EnsembleCrossEntropyGradKernel<false><<<blocks, kEnsembleBlock, 0, stream>>>(
        scores, const_score, labels, data_weights, row_mult, first_active_row,
        num_data, out_grads, out_hess, use_lean, nullptr, 0);
  }
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

void EnsembleLaunchValidLossSum(
    const double* scores, const label_t* labels, const label_t* data_weights,
    const data_size_t* valid_indices, const data_size_t num_valid,
    const EnsembleValidMetricKind metric_kind, const double sigmoid,
    const double focal_gamma, const double focal_alpha,
    double* out_sum_loss, cudaStream_t stream, const bool zero_output) {
  if (zero_output) {
    CUDASUCCESS_OR_FATAL(cudaMemsetAsync(out_sum_loss, 0, sizeof(double), stream));
  }
  if (num_valid <= 0) {
    return;
  }
  const int blocks = std::min(512, CUDABlockCount(num_valid, kEnsembleBlock));
  EnsembleValidLossSumKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
      scores, labels, data_weights, valid_indices, num_valid,
      static_cast<int>(metric_kind), sigmoid, focal_gamma, focal_alpha, out_sum_loss);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

namespace {

__global__ void EnsembleBreimanAccumLeafKernel(
    const int* __restrict__ row_to_leaf,
    const data_size_t* __restrict__ bag_indices,
    const data_size_t bag_cnt,
    const label_t* __restrict__ labels,
    const label_t* __restrict__ data_weights,
    const uint8_t* __restrict__ row_mult,
    const double label_w_neg,
    const double label_w_pos,
    const int num_leaves,
    double* __restrict__ sum_wy,
    double* __restrict__ sum_w) {
  const data_size_t i = static_cast<data_size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= bag_cnt) {
    return;
  }
  const data_size_t row = (bag_indices != nullptr) ? __ldg(bag_indices + i) : i;
  const uint8_t rm = (row_mult != nullptr) ? __ldg(row_mult + row) : 1u;
  if (rm == 0u) {
    return;
  }
  const int leaf = (num_leaves == 1) ? 0 : __ldg(row_to_leaf + row);
  if (leaf < 0 || leaf >= num_leaves) {
    return;
  }
  const bool is_pos = (__ldg(labels + row) > 0);
  double w = (data_weights != nullptr) ? static_cast<double>(__ldg(data_weights + row)) : 1.0;
  if (rm > 1u) {
    w *= static_cast<double>(rm);
  }
  w *= is_pos ? label_w_pos : label_w_neg;
  if (w <= 0.0) {
    return;
  }
  atomicAdd(sum_w + leaf, w);
  if (is_pos) {
    atomicAdd(sum_wy + leaf, w);
  }
}

__global__ void EnsembleBreimanFinalizeLeafKernel(
    const double* __restrict__ sum_wy,
    const double* __restrict__ sum_w,
    const double safe_prior,
    const double safe_alpha,
    const double inv_sig,
    const int num_leaves,
    double* __restrict__ out_leaf_values) {
  const int leaf = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (leaf >= num_leaves) {
    return;
  }
  const double denom = sum_w[leaf] + safe_alpha;
  const double p_hat = (denom > 0.0) ? ((sum_wy[leaf] + safe_alpha * safe_prior) / denom) : safe_prior;
  const double pc = fmin(1.0 - 1e-6, fmax(1e-6, p_hat));
  out_leaf_values[leaf] = log(pc / (1.0 - pc)) * inv_sig;
}

}  // namespace

void EnsembleLaunchBreimanBinaryRFLeaves(
    const int* row_to_leaf, const data_size_t* bag_indices, const data_size_t bag_cnt,
    const label_t* labels, const label_t* data_weights, const uint8_t* row_mult,
    const double prior, const double alpha, const double sigmoid,
    const double label_w_neg, const double label_w_pos,
    const int num_leaves, double* scratch_2l, double* out_leaf_values, cudaStream_t stream) {
  if (num_leaves <= 0 || out_leaf_values == nullptr) {
    return;
  }
  CUDASUCCESS_OR_FATAL(cudaMemsetAsync(scratch_2l, 0, sizeof(double) * 2 * static_cast<size_t>(num_leaves), stream));
  double* sum_wy = scratch_2l;
  double* sum_w = scratch_2l + num_leaves;
  if (bag_cnt > 0 && (num_leaves == 1 || row_to_leaf != nullptr)) {
    const int blocks = CUDABlockCount(bag_cnt, kEnsembleBlock);
    EnsembleBreimanAccumLeafKernel<<<blocks, kEnsembleBlock, 0, stream>>>(
        row_to_leaf, bag_indices, bag_cnt, labels, data_weights, row_mult,
        label_w_neg, label_w_pos, num_leaves, sum_wy, sum_w);
    CUDASUCCESS_OR_FATAL(cudaGetLastError());
  }
  const double safe_prior = std::min(1.0 - 1e-6, std::max(1e-6, prior));
  const double safe_alpha = std::max(0.0, alpha);
  const double inv_sig = (std::fabs(sigmoid) > kEpsilon) ? (1.0 / sigmoid) : 1.0;
  const int leaf_blocks = CUDABlockCount(num_leaves, kEnsembleBlock);
  EnsembleBreimanFinalizeLeafKernel<<<leaf_blocks, kEnsembleBlock, 0, stream>>>(
      sum_wy, sum_w, safe_prior, safe_alpha, inv_sig, num_leaves, out_leaf_values);
  CUDASUCCESS_OR_FATAL(cudaGetLastError());
}

}  // namespace Falcata

#endif  // USE_CUDA
