/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/backends/ml_drift/prefill_tiled_quantized_fc.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected_util.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/compiler_options.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/util.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift

namespace litert::tensor {
namespace ml_drift = ::ml_drift;
namespace {

constexpr int kTileKSlices = 2;  // BK = 8 channels, double-buffered in __local
constexpr int kTileK = kTileKSlices * 4;

struct TileConfig {
  int tile_m = 128;      // 64 or 128 tokens per WG
  int n_slices = 32;     // 16 (BN=64) or 32 (BN=128) output vec4 slices/WG
  int wg_size = 256;     // 128 or 256 threads
  int tn_cols = 16;      // n_slices / 2 (8 or 16)
  int tm_rows = 16;      // tile_m / m_per_thread (8 or 16)
  int m_per_thread = 8;  // 8 (128x128, 128x64, 64x128) or 4 (64x64)
};

TileConfig SelectTileConfig(const ml_drift::GpuInfo& gpu_info,
                            ml_drift::DataType dst_dtype, int total_spatial,
                            int dst_slices) {
  const bool is_f16 = dst_dtype == ml_drift::DataType::kFloat16;
  const int cu_count = std::max(1, gpu_info.GetComputeUnitsCount());
  const int min_wgs_128x128 = cu_count * 4;
  const int min_wgs_128x64 = cu_count * 2;

  if (const char* env = std::getenv("LRT_PREFILL_TILED_FC_TILE");
      env != nullptr && env[0] != '\0') {
    const absl::string_view sv(env);
    if (sv == "64x64") return {64, 16, 128, 8, 16, 4};
    if (sv == "64x128") return {64, 32, 128, 16, 8, 8};
    if (sv == "128x64") return {128, 16, 128, 8, 16, 8};
    if (sv == "128x128") return {128, 32, 256, 16, 16, 8};
  }

  // Keep double-buffered __local memory <= 12 KiB on WebGPU FP32 (<= 8 KiB in
  // FP16).
  if (gpu_info.IsApiWebGpu() && !is_f16) {
    if (total_spatial >= 96 &&
        ml_drift::DivideRoundUp(total_spatial, 128) *
                ml_drift::DivideRoundUp(dst_slices, 16) >=
            min_wgs_128x64) {
      return {128, 16, 128, 8, 16, 8};
    }
    return {64, 16, 128, 8, 16, 4};
  }

  if (total_spatial < 96) {
    if (dst_slices >= 32 && (dst_slices % 32 == 0 || dst_slices >= 256)) {
      return {64, 32, 128, 16, 8, 8};
    }
    return {64, 16, 128, 8, 16, 4};
  }

  const int m128 = ml_drift::DivideRoundUp(total_spatial, 128);
  const int n32 = ml_drift::DivideRoundUp(dst_slices, 32);
  if (dst_slices >= 32 && (dst_slices % 32 == 0 || dst_slices >= 512) &&
      m128 * n32 >= min_wgs_128x128) {
    return {128, 32, 256, 16, 16, 8};
  }

  const int n16 = ml_drift::DivideRoundUp(dst_slices, 16);
  if (m128 * n16 >= min_wgs_128x64) {
    return {128, 16, 128, 8, 16, 8};
  }
  return {64, 16, 128, 8, 16, 4};
}

enum class EnableState { kAuto, kForcedOn, kForcedOff };

EnableState GetPrefillTiledFcEnableState() {
  if (const char* env = std::getenv("LRT_PREFILL_TILED_FC");
      env != nullptr && env[0] != '\0') {
    const absl::string_view sv(env);
    if (sv == "0" || sv == "false") return EnableState::kForcedOff;
    if (sv == "1" || sv == "true") return EnableState::kForcedOn;
  }
  return EnableState::kAuto;
}

int RangeShiftForStorageType(ml_drift::DataType storage_type) {
  if (storage_type == ml_drift::DataType::kUint8) return 128;
  if (storage_type == ml_drift::DataType::kUint4) return 8;
  if (storage_type == ml_drift::DataType::kUint2) return 2;
  return 0;
}

int ExactLog2(int v) {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
  while (v > 1) {
    v >>= 1;
    ++s;
  }
  return s;
}

std::string RawWeightTypeName(const ml_drift::WeightsDescription& desc) {
  if (desc.type == ml_drift::DataType::kUint8) return "uint4";
  if (desc.type == ml_drift::DataType::kUint4) {
    return desc.IsLinearLayout() ? "uint2" : "ushort4";
  }
  return desc.IsLinearLayout() ? "uint" : "uchar4";
}

std::string RawWeightZeroInit(const ml_drift::WeightsDescription& desc) {
  if (desc.type == ml_drift::DataType::kUint8) return "ucl::Init<uint4>(0u)";
  if (desc.type == ml_drift::DataType::kUint4) {
    return desc.IsLinearLayout() ? "ucl::Init<uint2>(0u)"
                                 : "ucl::Init<ushort4>(0)";
  }
  return desc.IsLinearLayout() ? "0u" : "ucl::Init<uchar4>(0)";
}

void AppendRawWeightRead(const ml_drift::WeightsDescription& desc,
                         absl::string_view dst_var,
                         absl::string_view src_s_expr, absl::string_view indent,
                         std::string* c) {
  if (desc.IsLinearLayout()) {
    absl::StrAppend(c, indent, dst_var, " = args.weights.Read((", src_s_expr,
                    ") * args.dst_tensor.Slices() + b_dst_s);\n");
  } else {
    absl::StrAppend(c, indent, dst_var, " = args.weights.Read(b_dst_s, ",
                    src_s_expr, ");\n");
  }
}

void AppendUnpackRawWeight(const ml_drift::WeightsDescription& desc,
                           bool signed_int8_xor, absl::string_view raw_var,
                           absl::string_view indent, std::string* c) {
  if (desc.type == ml_drift::DataType::kUint8) {
    if (signed_int8_xor) {
      absl::StrAppend(c, indent,
                      "w0 = ucl::Convert<Type>(ucl::Reinterpret<uint, char4>(",
                      raw_var, ".x ^ 0x80808080u));\n", indent,
                      "w1 = ucl::Convert<Type>(ucl::Reinterpret<uint, char4>(",
                      raw_var, ".y ^ 0x80808080u));\n", indent,
                      "w2 = ucl::Convert<Type>(ucl::Reinterpret<uint, char4>(",
                      raw_var, ".z ^ 0x80808080u));\n", indent,
                      "w3 = ucl::Convert<Type>(ucl::Reinterpret<uint, char4>(",
                      raw_var, ".w ^ 0x80808080u));\n");
    } else {
      absl::StrAppend(c, indent, "ucl::U32x4ToU8x16AsVec4x4<SType>(", raw_var,
                      ", w0, w1, w2, w3);\n");
    }
    return;
  }
  if (desc.type == ml_drift::DataType::kUint4) {
    if (desc.IsLinearLayout()) {
      absl::StrAppend(c, indent, "ucl::U32x2ToU4x16AsVec4x4<SType>(", raw_var,
                      ", w0, w1, w2, w3);\n");
    } else {
      absl::StrAppend(c, indent, "ucl::U16x4ToU4x16AsVec4x4<SType>(", raw_var,
                      ", w0, w1, w2, w3);\n");
    }
    return;
  }
  if (desc.IsLinearLayout()) {
    absl::StrAppend(c, indent, "ucl::U32x1ToU2x16AsVec4x4<SType>(", raw_var,
                    ", w0, w1, w2, w3);\n");
  } else {
    absl::StrAppend(c, indent, "ucl::U8x4ToU2x16AsVec4x4<SType>(", raw_var,
                    ", w0, w1, w2, w3);\n");
  }
}

void AppendLocalScaleBiasLoad(const ml_drift::OHWI& scale_zp_shape,
                              ml_drift::DataType weights_type,
                              int effective_range_shift,
                              bool is_block_quantized, bool has_zero_point,
                              absl::string_view group_expr,
                              absl::string_view indent, std::string* c) {
  if (is_block_quantized) {
    absl::StrAppend(c, indent,
                    "Type w_scale = args.weights_scale.Read(b_dst_s, 0, ",
                    group_expr, ");\n");
    if (has_zero_point) {
      absl::StrAppend(c, indent,
                      "Type w_zp = args.weights_zero_point.Read(b_dst_s, 0, ",
                      group_expr, ");\n");
      if (effective_range_shift != 0) {
        absl::StrAppend(c, indent, "Type w_bias = -w_scale * (ucl::Init<Type>(",
                        effective_range_shift, ".0f) + w_zp);\n");
      } else {
        absl::StrAppend(c, indent, "Type w_bias = -w_scale * w_zp;\n");
      }
    } else if (effective_range_shift != 0) {
      absl::StrAppend(c, indent, "Type w_bias = -w_scale * ucl::Init<Type>(",
                      effective_range_shift, ".0f);\n");
    }
    return;
  }

  if (ml_drift::fc::IsLinearQuantized(weights_type, scale_zp_shape)) {
    absl::StrAppend(c, indent,
                    "Type w_scale = args.weights_scale.Read(b_dst_s);\n");
    if (has_zero_point) {
      absl::StrAppend(c, indent,
                      "Type w_zp = args.weights_zero_point.Read(b_dst_s);\n");
      if (effective_range_shift != 0) {
        absl::StrAppend(c, indent, "Type w_bias = -w_scale * (ucl::Init<Type>(",
                        effective_range_shift, ".0f) + w_zp);\n");
      } else {
        absl::StrAppend(c, indent, "Type w_bias = -w_scale * w_zp;\n");
      }
    } else if (effective_range_shift != 0) {
      absl::StrAppend(c, indent, "Type w_bias = -w_scale * ucl::Init<Type>(",
                      effective_range_shift, ".0f);\n");
    }
    return;
  }

  absl::StrAppend(
      c, indent,
      "Type w_scale = ucl::Convert<Type>(ucl::Init<float4>(args.scale));\n");
  if (has_zero_point) {
    absl::StrAppend(
        c, indent,
        "Type w_zp = "
        "ucl::Convert<Type>(ucl::Init<float4>(args.zero_point));\n");
    if (effective_range_shift != 0) {
      absl::StrAppend(c, indent, "Type w_bias = -w_scale * (ucl::Init<Type>(",
                      effective_range_shift, ".0f) + w_zp);\n");
    } else {
      absl::StrAppend(c, indent, "Type w_bias = -w_scale * w_zp;\n");
    }
  } else if (effective_range_shift != 0) {
    absl::StrAppend(c, indent, "Type w_bias = -w_scale * ucl::Init<Type>(",
                    effective_range_shift, ".0f);\n");
  }
}

// Emits a register-double-buffered BK=8 outer-product compute block for
// compile-time buffer index `buf_idx` (0 or 1), using 16-byte aligned LDS.128
// vector loads on OpenCL.
void AppendComputeBk8(const TileConfig& tile,
                      ml_drift::CalculationsPrecision precision, bool use_fma,
                      bool use_opencl_aligned_vec4, absl::string_view buf_idx,
                      absl::string_view indent, std::string* c) {
  auto emit_load_k = [&](int k, int slot, bool decl) {
    const std::string p = decl ? "AccType " : "";
    const std::string sp = decl ? "AccSType " : "";
    const std::string s = std::to_string(slot);
    if (precision == ml_drift::CalculationsPrecision::kF32F16) {
      absl::StrAppend(c, indent, p, "b0_", s,
                      " = ucl::Convert<AccType>(b_smem[", buf_idx, "][", k,
                      "][tn]);\n");
      absl::StrAppend(c, indent, p, "b1_", s,
                      " = ucl::Convert<AccType>(b_smem[", buf_idx, "][", k,
                      "][tn + ", tile.tn_cols, "]);\n");
    } else {
      absl::StrAppend(c, indent, p, "b0_", s, " = b_smem[", buf_idx, "][", k,
                      "][tn];\n");
      absl::StrAppend(c, indent, p, "b1_", s, " = b_smem[", buf_idx, "][", k,
                      "][tn + ", tile.tn_cols, "];\n");
    }
    if (use_opencl_aligned_vec4) {
      if (tile.m_per_thread == 8) {
        absl::StrAppend(c, indent, p, "av0_", s,
                        " = ((const __local AccType*)(&a_smem[", buf_idx, "][",
                        k, "][0]))[tm * 2];\n");
        absl::StrAppend(c, indent, p, "av1_", s,
                        " = ((const __local AccType*)(&a_smem[", buf_idx, "][",
                        k, "][0]))[tm * 2 + 1];\n");
      } else {
        absl::StrAppend(c, indent, p, "av0_", s,
                        " = ((const __local AccType*)(&a_smem[", buf_idx, "][",
                        k, "][0]))[tm];\n");
      }
    } else {
      for (int i = 0; i < tile.m_per_thread; ++i) {
        if (precision == ml_drift::CalculationsPrecision::kF32F16) {
          absl::StrAppend(c, indent, sp, "a", i, "_", s,
                          " = ucl::Convert<AccSType>(a_smem[", buf_idx, "][", k,
                          "][t_base + ", i, "]);\n");
        } else {
          absl::StrAppend(c, indent, sp, "a", i, "_", s, " = a_smem[", buf_idx,
                          "][", k, "][t_base + ", i, "];\n");
        }
      }
    }
  };

  auto emit_fma_slot = [&](int slot) {
    const std::string s = std::to_string(slot);
    if (use_opencl_aligned_vec4) {
      const char* comps[8] = {"av0_", "av0_", "av0_", "av0_",
                              "av1_", "av1_", "av1_", "av1_"};
      const char* swiz[8] = {".x", ".y", ".z", ".w", ".x", ".y", ".z", ".w"};
      for (int i = 0; i < tile.m_per_thread; ++i) {
        const std::string a_expr = absl::StrCat(comps[i], s, swiz[i]);
        if (use_fma) {
          absl::StrAppend(c, indent, "c0_", i, " = fma(ucl::Init<AccType>(",
                          a_expr, "), b0_", s, ", c0_", i, ");\n");
          absl::StrAppend(c, indent, "c1_", i, " = fma(ucl::Init<AccType>(",
                          a_expr, "), b1_", s, ", c1_", i, ");\n");
        } else {
          absl::StrAppend(c, indent, "c0_", i, " += ", a_expr, " * b0_", s,
                          ";\n");
          absl::StrAppend(c, indent, "c1_", i, " += ", a_expr, " * b1_", s,
                          ";\n");
        }
      }
    } else {
      for (int i = 0; i < tile.m_per_thread; ++i) {
        const std::string a_expr = absl::StrCat("a", i, "_", s);
        if (use_fma) {
          absl::StrAppend(c, indent, "c0_", i, " = fma(ucl::Init<AccType>(",
                          a_expr, "), b0_", s, ", c0_", i, ");\n");
          absl::StrAppend(c, indent, "c1_", i, " = fma(ucl::Init<AccType>(",
                          a_expr, "), b1_", s, ", c1_", i, ");\n");
        } else {
          absl::StrAppend(c, indent, "c0_", i, " += ", a_expr, " * b0_", s,
                          ";\n");
          absl::StrAppend(c, indent, "c1_", i, " += ", a_expr, " * b1_", s,
                          ";\n");
        }
      }
    }
  };

  absl::StrAppend(c, indent, "{\n");
  emit_load_k(/*k=*/0, /*slot=*/0, /*decl=*/true);
  for (int k = 0; k < 8; ++k) {
    const int cur = k & 1;
    const int nxt = cur ^ 1;
    if (k < 7) {
      emit_load_k(k + 1, nxt, /*decl=*/(k == 0));
    }
    emit_fma_slot(cur);
  }
  absl::StrAppend(c, indent, "}\n");
}

class PrefillTiledQuantizedFullyConnected : public ml_drift::GPUOperation {
 public:
  PrefillTiledQuantizedFullyConnected() = default;
  PrefillTiledQuantizedFullyConnected(PrefillTiledQuantizedFullyConnected&&) =
      default;
  PrefillTiledQuantizedFullyConnected& operator=(
      PrefillTiledQuantizedFullyConnected&&) = default;
  PrefillTiledQuantizedFullyConnected(
      const PrefillTiledQuantizedFullyConnected&) = delete;
  PrefillTiledQuantizedFullyConnected& operator=(
      const PrefillTiledQuantizedFullyConnected&) = delete;

  std::vector<ml_drift::int3> GetPossibleKernelWorkGroups(
      ml_drift::TuningType tuning_type, const ml_drift::GpuInfo& gpu_info,
      const ml_drift::KernelInfo& kernel_info) const override {
    return {work_group_size_};
  }

  ml_drift::int3 GetGridSize() const override {
    const int total_spatial =
        dst_[0]->Batch() * dst_[0]->Height() * dst_[0]->Width();
    const int m_tiles = ml_drift::DivideRoundUp(total_spatial, tile_.tile_m);
    const int n_tiles =
        ml_drift::DivideRoundUp(dst_[0]->Slices(), tile_.n_slices);
    return ml_drift::int3(tile_.wg_size * n_tiles, m_tiles, 1);
  }

  static std::unique_ptr<PrefillTiledQuantizedFullyConnected> Create(
      const ml_drift::GpuInfo& gpu_info,
      ml_drift::CalculationsPrecision precision,
      const ml_drift::TensorDescriptor& src,
      const ml_drift::TensorDescriptor& dst,
      const ml_drift::ExternalWeights& weights,
      const ml_drift::TensorDescriptor* bias, const ml_drift::BHWC& dst_shape) {
    auto op = std::make_unique<PrefillTiledQuantizedFullyConnected>();
    const ml_drift::WeightsDescription& weights_desc = weights.desc;
    const ml_drift::OHWI& weights_shape = weights.shape;
    const ml_drift::DataType weights_type =
        ml_drift::fc::GetDataTypeForWeights(weights_desc.type);
    const ml_drift::OHWI scale_zp_shape =
        weights.scale ? weights.scale_zp_shape : ml_drift::OHWI(1, 1, 1, 1);
    const bool has_bias = bias != nullptr;
    const bool has_zero_point =
        weights.zero_point != nullptr || weights.scalar_zero_point.has_value();

    const int dst_slices = ml_drift::DivideRoundUp(weights_shape.o, 4);
    const int src_slices = ml_drift::DivideRoundUp(weights_shape.i, 4);
    const int total_spatial = dst_shape.b * dst_shape.h * dst_shape.w;

    const TileConfig tile = SelectTileConfig(gpu_info, dst.GetDataType(),
                                             total_spatial, dst_slices);
    op->tile_ = tile;

    op->AddSrcTensor("src_tensor", src);
    op->AddDstTensor("dst_tensor", dst);
    int src_group_size = 0;
    if (scale_zp_shape.i != 1) {
      const int src_groups = scale_zp_shape.i;
      src_group_size = src_slices / src_groups;
      op->args_.AddInt("src_groups", src_groups);
      op->args_.AddInt("src_group_size", src_group_size);
    }

    op->work_group_size_ = ml_drift::int3(tile.wg_size, 1, 1);
    op->work_group_launch_order_ = ml_drift::int3(1, 0, 2);

    op->code_ = GenerateKernelCode(
        src, dst, dst_shape, precision, gpu_info, weights_desc, weights_type,
        scale_zp_shape, src_group_size, has_bias, has_zero_point, tile);

    if (gpu_info.IsApiOpenCl()) {
      op->compiler_options_.push_back(
          ml_drift::CompilerOptions::kClFastRelaxedMath);
    }

    ml_drift::fc::AddWeightsArguments(weights, /*vec_size=*/16, op.get());
    if (bias != nullptr) {
      op->AddSrcTensor("biases", *bias);
    }
    op->flops_ = static_cast<uint64_t>(dst_shape.b) * dst_shape.h *
                 dst_shape.w * dst_shape.c * weights_shape.i * 2ULL;
    return op;
  }

 private:
  static std::string GenerateKernelCode(
      const ml_drift::TensorDescriptor& src,
      const ml_drift::TensorDescriptor& dst, const ml_drift::BHWC& dst_shape,
      ml_drift::CalculationsPrecision precision,
      const ml_drift::GpuInfo& gpu_info,
      const ml_drift::WeightsDescription& weights_desc,
      ml_drift::DataType weights_type, const ml_drift::OHWI& scale_zp_shape,
      int src_group_size, bool has_bias, bool has_zero_point,
      const TileConfig& tile) {
    const ml_drift::DataType acc_type =
        precision == ml_drift::CalculationsPrecision::kF16
            ? ml_drift::DataType::kFloat16
            : ml_drift::DataType::kFloat32;
    const std::string zero_val = ml_drift::GetZeroValue(acc_type);
    const std::string stype_zero = ml_drift::GetZeroValue(dst.GetDataType());
    const bool w_only = (dst_shape.b == 1 && dst_shape.h == 1);
    const int total_spatial = dst_shape.b * dst_shape.h * dst_shape.w;
    const bool is_block_quantized =
        ml_drift::fc::IsBlockQuantized(weights_type, scale_zp_shape);
    const int group_shift = is_block_quantized ? ExactLog2(src_group_size) : -1;
    const bool signed_int8_xor =
        weights_desc.type == ml_drift::DataType::kUint8 &&
        (gpu_info.IsApiOpenCl() || gpu_info.IsApiMetal());
    const int effective_range_shift =
        signed_int8_xor ? 0 : RangeShiftForStorageType(weights_desc.type);
    const bool needs_bias_term = effective_range_shift != 0 || has_zero_point;
    // Symmetric XOR per-channel INT8 needs only a single 4-reg `w_scale`
    // (no `w_bias`), so hoisting it before the K-loop stays below 128 regs/
    // thread while avoiding per-tile scale loads (`+10%` on `int8_pc`).
    // Blockwise / biased formats keep `w_scale`/`w_bias` local inside
    // `if (b_loader)` after compute to save 8 live registers across the WG.
    const bool hoist_pc_scale = !is_block_quantized && !needs_bias_term;
    const bool use_fma = ml_drift::fc::UseFMA(gpu_info);
    const bool use_opencl_aligned_vec4 =
        gpu_info.IsApiOpenCl() &&
        precision != ml_drift::CalculationsPrecision::kF32F16;

    const int b_active_threads = tile.n_slices * kTileKSlices;  // 32 or 64
    const int a_iters = (tile.tile_m * kTileKSlices) / tile.wg_size;  // 1 or 2
    const std::string raw_w_type = RawWeightTypeName(weights_desc);
    const std::string raw_w_zero = RawWeightZeroInit(weights_desc);

    auto emit_store_a = [&](absl::string_view buf_expr,
                            absl::string_view av_prefix,
                            absl::string_view indent, std::string* out) {
      if (a_iters == 1) {
        absl::StrAppend(out, indent, "a_smem[", buf_expr,
                        "][a_k0][a_t] = ", av_prefix, "0.x;\n");
        absl::StrAppend(out, indent, "a_smem[", buf_expr,
                        "][a_k0 + 1][a_t] = ", av_prefix, "0.y;\n");
        absl::StrAppend(out, indent, "a_smem[", buf_expr,
                        "][a_k0 + 2][a_t] = ", av_prefix, "0.z;\n");
        absl::StrAppend(out, indent, "a_smem[", buf_expr,
                        "][a_k0 + 3][a_t] = ", av_prefix, "0.w;\n");
      } else {
        for (int i = 0; i < 2; ++i) {
          absl::StrAppend(out, indent, "a_smem[", buf_expr, "][", i * 4,
                          "][a_t] = ", av_prefix, i, ".x;\n");
          absl::StrAppend(out, indent, "a_smem[", buf_expr, "][", i * 4 + 1,
                          "][a_t] = ", av_prefix, i, ".y;\n");
          absl::StrAppend(out, indent, "a_smem[", buf_expr, "][", i * 4 + 2,
                          "][a_t] = ", av_prefix, i, ".z;\n");
          absl::StrAppend(out, indent, "a_smem[", buf_expr, "][", i * 4 + 3,
                          "][a_t] = ", av_prefix, i, ".w;\n");
        }
      }
    };

    // Loads `w_scale`/`w_bias` locally inside `if (b_loader)` AFTER compute so
    // non-loader threads (75% of WG) and the register-double-buffered compute
    // loop never hold scale/bias registers live (freeing 8 regs/thread!).
    auto emit_dequant_store_b = [&](absl::string_view buf_expr,
                                    absl::string_view raw_var,
                                    absl::string_view k_base_expr,
                                    absl::string_view indent,
                                    std::string* out) {
      absl::StrAppend(out, indent, "if (b_loader) {\n");
      absl::StrAppend(out, indent, "  Type w0 = ucl::Init<Type>(", stype_zero,
                      ");\n");
      absl::StrAppend(out, indent, "  Type w1 = ucl::Init<Type>(", stype_zero,
                      ");\n");
      absl::StrAppend(out, indent, "  Type w2 = ucl::Init<Type>(", stype_zero,
                      ");\n");
      absl::StrAppend(out, indent, "  Type w3 = ucl::Init<Type>(", stype_zero,
                      ");\n");
      absl::StrAppend(out, indent, "  if (b_valid && ((", k_base_expr,
                      ") + b_ks) < src_end_slice) {\n");
      if (!hoist_pc_scale) {
        const std::string group_expr =
            k_base_expr == "0"
                ? "0"
                : (group_shift >= 0
                       ? absl::StrCat("(", k_base_expr, ") >> ", group_shift)
                       : absl::StrCat("(", k_base_expr,
                                      ") / args.src_group_size"));
        AppendLocalScaleBiasLoad(scale_zp_shape, weights_type,
                                 effective_range_shift, is_block_quantized,
                                 has_zero_point, group_expr,
                                 absl::StrCat(indent, "    "), out);
      }
      AppendUnpackRawWeight(weights_desc, signed_int8_xor, raw_var,
                            absl::StrCat(indent, "    "), out);
      if (needs_bias_term) {
        if (use_fma) {
          absl::StrAppend(out, indent, "    w0 = fma(w0, w_scale, w_bias);\n");
          absl::StrAppend(out, indent, "    w1 = fma(w1, w_scale, w_bias);\n");
          absl::StrAppend(out, indent, "    w2 = fma(w2, w_scale, w_bias);\n");
          absl::StrAppend(out, indent, "    w3 = fma(w3, w_scale, w_bias);\n");
        } else {
          absl::StrAppend(out, indent, "    w0 = w0 * w_scale + w_bias;\n");
          absl::StrAppend(out, indent, "    w1 = w1 * w_scale + w_bias;\n");
          absl::StrAppend(out, indent, "    w2 = w2 * w_scale + w_bias;\n");
          absl::StrAppend(out, indent, "    w3 = w3 * w_scale + w_bias;\n");
        }
      } else {
        absl::StrAppend(out, indent, "    w0 = w0 * w_scale;\n");
        absl::StrAppend(out, indent, "    w1 = w1 * w_scale;\n");
        absl::StrAppend(out, indent, "    w2 = w2 * w_scale;\n");
        absl::StrAppend(out, indent, "    w3 = w3 * w_scale;\n");
      }
      absl::StrAppend(out, indent, "  }\n");
      absl::StrAppend(out, indent, "  b_smem[", buf_expr,
                      "][b_k0][b_n] = w0;\n");
      absl::StrAppend(out, indent, "  b_smem[", buf_expr,
                      "][b_k0 + 1][b_n] = w1;\n");
      absl::StrAppend(out, indent, "  b_smem[", buf_expr,
                      "][b_k0 + 2][b_n] = w2;\n");
      absl::StrAppend(out, indent, "  b_smem[", buf_expr,
                      "][b_k0 + 3][b_n] = w3;\n");
      absl::StrAppend(out, indent, "}\n");
    };

    auto emit_pipeline_phase = [&](absl::string_view cur_buf,
                                   absl::string_view nxt_buf,
                                   absl::string_view k_expr,
                                   absl::string_view indent, std::string* out) {
      absl::StrAppend(out, indent, "{\n");
      for (int i = 0; i < a_iters; ++i) {
        absl::StrAppend(out, indent, "  Type next_av", i, " = ucl::Init<Type>(",
                        stype_zero, ");\n");
        const std::string src_s_expr =
            a_iters == 1 ? absl::StrCat("(", k_expr, ") + a_ks")
                         : absl::StrCat("(", k_expr, ") + ", i);
        absl::StrAppend(out, indent, "  if (a_valid && (", src_s_expr,
                        ") < src_end_slice) {\n");
        if (w_only) {
          absl::StrAppend(out, indent, "    next_av", i,
                          " = args.src_tensor.Read(a_sp, 0, ", src_s_expr,
                          ", 0);\n");
        } else {
          absl::StrAppend(out, indent, "    next_av", i,
                          " = args.src_tensor.Read(a_x, a_y, ", src_s_expr,
                          ", a_b);\n");
        }
        absl::StrAppend(out, indent, "  }\n");
      }
      absl::StrAppend(out, indent, "  ", raw_w_type, " next_w = ", raw_w_zero,
                      ";\n");
      absl::StrAppend(out, indent, "  if (b_valid && ((", k_expr,
                      ") + b_ks) < src_end_slice) {\n");
      AppendRawWeightRead(weights_desc, "next_w",
                          absl::StrCat("(", k_expr, ") + b_ks"),
                          absl::StrCat(indent, "    "), out);
      absl::StrAppend(out, indent, "  }\n");

      AppendComputeBk8(tile, precision, use_fma, use_opencl_aligned_vec4,
                       cur_buf, absl::StrCat(indent, "  "), out);

      emit_store_a(nxt_buf, "next_av", absl::StrCat(indent, "  "), out);
      emit_dequant_store_b(nxt_buf, "next_w", k_expr,
                           absl::StrCat(indent, "  "), out);
      absl::StrAppend(out, indent, "  ucl::SyncThreads<WorkGroup, Local>();\n");
      absl::StrAppend(out, indent, "}\n");
    };

    std::string c;
    c += "MAIN_FUNCTION($0) {\n";
    c += "  int m_tile = ucl::GetGroupId<0>();\n";
    c += "  int n_tile = ucl::GetGroupId<1>();\n";
    c += "  int lid = ucl::GetLocalId<0>();\n";
    absl::StrAppend(&c, "  int m_base = m_tile * ", tile.tile_m, ";\n");
    absl::StrAppend(&c, "  int n_slice_base = n_tile * ", tile.n_slices, ";\n");
    c += "  int dst_end_slice = args.dst_tensor.Slices();\n";
    c += "  int src_end_slice = args.src_tensor.Slices();\n";
    if (w_only) {
      c += "  int total_sp = args.dst_tensor.Width();\n";
    } else {
      absl::StrAppend(&c, "  int total_sp = ", total_spatial, ";\n");
    }

    if (use_opencl_aligned_vec4) {
      absl::StrAppend(&c, "  __local SType a_smem[2][", kTileK, "][",
                      tile.tile_m, "] __attribute__((aligned(16)));\n");
    } else {
      absl::StrAppend(&c, "  __local SType a_smem[2][", kTileK, "][",
                      tile.tile_m, "];\n");
    }
    absl::StrAppend(&c, "  __local Type b_smem[2][", kTileK, "][",
                    tile.n_slices, "];\n");

    const int tn_mask = tile.tn_cols - 1;
    const int tm_shift = tile.tn_cols == 16 ? 4 : 3;
    absl::StrAppend(&c, "  int tn = lid & ", tn_mask, ";\n");
    absl::StrAppend(&c, "  int tm = lid >> ", tm_shift, ";\n");
    absl::StrAppend(&c, "  int t_base = tm * ", tile.m_per_thread, ";\n");

    for (int o = 0; o < 2; ++o) {
      for (int i = 0; i < tile.m_per_thread; ++i) {
        absl::StrAppend(&c, "  AccType c", o, "_", i, " = ucl::Init<AccType>(",
                        zero_val, ");\n");
      }
    }

    const int b_n_mask = tile.n_slices - 1;
    const int b_k_shift = tile.n_slices == 32 ? 5 : 4;
    absl::StrAppend(&c, "  int b_n = lid & ", b_n_mask, ";\n");
    absl::StrAppend(&c, "  int b_ks = lid >> ", b_k_shift, ";\n");
    c += "  int b_k0 = b_ks * 4;\n";
    c += "  int b_dst_s = n_slice_base + b_n;\n";
    absl::StrAppend(&c, "  bool b_loader = (lid < ", b_active_threads, ");\n");
    c += "  bool b_valid = b_loader && (b_dst_s < dst_end_slice);\n";

    const int a_t_mask = tile.tile_m - 1;
    const int a_s_shift = tile.tile_m == 128 ? 7 : 6;
    absl::StrAppend(&c, "  int a_t = lid & ", a_t_mask, ";\n");
    if (a_iters == 1) {
      absl::StrAppend(&c, "  int a_ks = lid >> ", a_s_shift, ";\n");
      c += "  int a_k0 = a_ks * 4;\n";
    }
    c += "  int a_sp = m_base + a_t;\n";
    c += "  bool a_valid = a_sp < total_sp;\n";
    if (!w_only) {
      c += "  int a_sp_clamped = min(a_sp, total_sp - 1);\n";
      absl::StrAppend(&c, "  int a_b = a_sp_clamped % ", dst_shape.b, ";\n");
      absl::StrAppend(&c, "  int a_x = (a_sp_clamped / ", dst_shape.b, ") % ",
                      dst_shape.w, ";\n");
      absl::StrAppend(&c, "  int a_y = a_sp_clamped / ",
                      dst_shape.b * dst_shape.w, ";\n");
    }

    if (hoist_pc_scale) {
      c += "  Type w_scale = ucl::Init<Type>(" + stype_zero + ");\n";
      c += "  if (b_valid) {\n";
      if (ml_drift::fc::IsLinearQuantized(weights_type, scale_zp_shape)) {
        c += "    w_scale = args.weights_scale.Read(b_dst_s);\n";
      } else {
        c += "    w_scale = "
             "ucl::Convert<Type>(ucl::Init<float4>(args.scale));\n";
      }
      c += "  }\n";
    }

    // Prologue: load tile 0 (k_slice = 0) into buffer 0.
    {
      for (int i = 0; i < a_iters; ++i) {
        absl::StrAppend(&c, "  Type av_init", i, " = ucl::Init<Type>(",
                        stype_zero, ");\n");
        const std::string ks_expr = a_iters == 1 ? "a_ks" : std::to_string(i);
        absl::StrAppend(&c, "  if (a_valid && ", ks_expr,
                        " < src_end_slice) {\n");
        if (w_only) {
          absl::StrAppend(&c, "    av_init", i,
                          " = args.src_tensor.Read(a_sp, 0, ", ks_expr,
                          ", 0);\n");
        } else {
          absl::StrAppend(&c, "    av_init", i,
                          " = args.src_tensor.Read(a_x, a_y, ", ks_expr,
                          ", a_b);\n");
        }
        c += "  }\n";
      }
      absl::StrAppend(&c, "  ", raw_w_type, " w_init = ", raw_w_zero, ";\n");
      c += "  if (b_valid && b_ks < src_end_slice) {\n";
      AppendRawWeightRead(weights_desc, "w_init", "b_ks", "    ", &c);
      c += "  }\n";
      emit_store_a("0", "av_init", "  ", &c);
      emit_dequant_store_b("0", "w_init", "0", "  ", &c);
    }
    c += "  ucl::SyncThreads<WorkGroup, Local>();\n";

    // Unrolled-by-2 double-buffered K-loop (compile-time constant buf 0 / 1).
    c += "  int k_slice = 2;\n";
    c += "  for (; k_slice + 2 < src_end_slice; k_slice += 4) {\n";
    emit_pipeline_phase("0", "1", "k_slice", "    ", &c);
    emit_pipeline_phase("1", "0", "k_slice + 2", "    ", &c);
    c += "  }\n";
    c += "  if (k_slice < src_end_slice) {\n";
    emit_pipeline_phase("0", "1", "k_slice", "    ", &c);
    AppendComputeBk8(tile, precision, use_fma, use_opencl_aligned_vec4, "1",
                     "    ", &c);
    c += "  } else {\n";
    AppendComputeBk8(tile, precision, use_fma, use_opencl_aligned_vec4, "0",
                     "    ", &c);
    c += "  }\n";

    // Output write with optional bias and ML Drift linkable `res_value`.
    for (int o = 0; o < 2; ++o) {
      absl::StrAppend(&c, "  {\n    int ds = n_slice_base + tn + ",
                      o * tile.tn_cols, ";\n");
      c += "    if (ds < dst_end_slice) {\n";
      if (has_bias) {
        c += "      args.dst_tensor::type bias_value = args.biases.Read(ds);\n";
      }
      for (int i = 0; i < tile.m_per_thread; ++i) {
        absl::StrAppend(&c, "      {\n        int sp = m_base + t_base + ", i,
                        ";\n");
        c += "        if (sp < total_sp) {\n";
        absl::StrAppend(&c,
                        "          args.dst_tensor::type res_value = "
                        "ucl::Convert<args.dst_tensor::type>(c",
                        o, "_", i, ");\n");
        if (has_bias) {
          c += "          res_value += bias_value;\n";
        }
        if (w_only) {
          c += "          args.dst_tensor.Write(res_value, sp, 0, ds, 0);\n";
        } else {
          absl::StrAppend(&c, "          int b_c = sp % ", dst_shape.b, ";\n");
          absl::StrAppend(&c, "          int x_c = (sp / ", dst_shape.b, ") % ",
                          dst_shape.w, ";\n");
          absl::StrAppend(&c, "          int y_c = sp / ",
                          dst_shape.b * dst_shape.w, ";\n");
          c += "          args.dst_tensor.Write(res_value, x_c, y_c, ds, "
               "b_c);\n";
        }
        c += "        }\n      }\n";
      }
      c += "    }\n  }\n";
    }
    c += "}\n";

    absl::StrReplaceAll(
        {{"SType", ml_drift::ToUclDataType(dst.GetDataType(), 1)},
         {"Type", ml_drift::ToUclDataType(dst.GetDataType(), 4)},
         {"AccSType", ml_drift::ToUclDataType(acc_type, 1)},
         {"AccType", ml_drift::ToUclDataType(acc_type, 4)}},
        &c);
    return c;
  }

  TileConfig tile_;
};

}  // namespace

std::optional<ml_drift::GpuModelBuilder::TensorHandle>
TryAddPrefillTiledQuantizedFullyConnected(
    ml_drift::GpuModelBuilder* builder,
    const ml_drift::GpuModelBuilder::TensorHandle& src,
    const ml_drift::GpuModelBuilder::Weights& weights,
    const ml_drift::GpuModelBuilder::TensorHandle* biases,
    absl::string_view op_name) {
  if (builder == nullptr) return std::nullopt;
  if (weights.shape.h != 1 || weights.shape.w != 1 || weights.shape.o <= 0 ||
      weights.shape.i <= 0) {
    return std::nullopt;
  }
  if (!weights.desc.IsI4O4()) return std::nullopt;
  if (weights.desc.type != ml_drift::DataType::kUint2 &&
      weights.desc.type != ml_drift::DataType::kUint4 &&
      weights.desc.type != ml_drift::DataType::kUint8) {
    return std::nullopt;
  }
  if (!weights.scale.has_value() || weights.scale_zp_shape.h != 1 ||
      weights.scale_zp_shape.w != 1 || weights.scale_zp_shape.o <= 1 ||
      weights.scale_zp_shape.i <= 0) {
    return std::nullopt;
  }

  const ml_drift::BHWC src_shape = src.tensor_desc.GetBHWCShape();
  const int total_spatial = src_shape.b * src_shape.h * src_shape.w;
  if (total_spatial < 32) return std::nullopt;

  const ml_drift::GpuInfo& gpu_info = builder->gpu_info();
  const ml_drift::DataType src_dtype = src.tensor_desc.GetDataType();
  const ml_drift::CalculationsPrecision precision =
      builder->GetConvPrecision(src_dtype);
  const EnableState enable_state = GetPrefillTiledFcEnableState();
  if (enable_state == EnableState::kForcedOff) return std::nullopt;
  if (enable_state == EnableState::kAuto) {
    if (gpu_info.IsApple() &&
        precision == ml_drift::CalculationsPrecision::kF16) {
      return std::nullopt;
    }
    if (gpu_info.IsAdreno()) return std::nullopt;
    // Skip narrow unaligned long-prefill shapes (e.g. N=260, dst_slices=65)
    // where 16-slice tiles waste >15% on the N tail vs conv_generic.
    const int dst_slices = ml_drift::DivideRoundUp(weights.shape.o, 4);
    if (total_spatial >= 128 && dst_slices < 128 && (dst_slices % 16) != 0) {
      return std::nullopt;
    }
  }

  if (src_dtype == ml_drift::DataType::kFloat16 &&
      weights.scale->tensor_desc.GetDataType() ==
          ml_drift::DataType::kFloat32) {
    return std::nullopt;
  }

  const int src_slices = ml_drift::DivideRoundUp(weights.shape.i, 4);
  if (weights.scale_zp_shape.i > 1) {
    if (src_slices % weights.scale_zp_shape.i != 0) return std::nullopt;
    const int src_group_size = src_slices / weights.scale_zp_shape.i;
    if (src_group_size < kTileKSlices || (src_group_size % kTileKSlices) != 0) {
      return std::nullopt;
    }
  }

  ml_drift::BHWC dst_shape = src_shape;
  dst_shape.c = weights.shape.o;
  auto dst = builder->AddTensor(dst_shape, src_dtype);

  ml_drift::ExternalWeights ext_weights;
  ext_weights.desc = weights.desc;
  ext_weights.shape = weights.shape;
  ext_weights.scale_zp_shape = weights.scale_zp_shape;
  ext_weights.scale = &weights.scale->tensor_desc;
  if (weights.zero_point.has_value()) {
    ext_weights.zero_point = &weights.zero_point->tensor_desc;
  }
  const ml_drift::TensorDescriptor* bias_desc =
      biases != nullptr ? &biases->tensor_desc : nullptr;

  auto fc_op = PrefillTiledQuantizedFullyConnected::Create(
      gpu_info, precision, src.tensor_desc, dst.tensor_desc, ext_weights,
      bias_desc, dst_shape);

  std::vector<ml_drift::GpuModelBuilder::ValueId> input_ids = {
      src.id, weights.weights.id, weights.scale->id};
  if (weights.zero_point.has_value()) {
    input_ids.push_back(weights.zero_point->id);
  }
  if (biases != nullptr) {
    input_ids.push_back(biases->id);
  }
  builder->AddGpuOperation(input_ids, {dst.id}, std::move(fc_op),
                           absl::StrCat("prefill_tiled_", op_name));
  return dst;
}

}  // namespace litert::tensor
