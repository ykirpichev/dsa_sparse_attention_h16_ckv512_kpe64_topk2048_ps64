// Torch extension for the single-launch cluster kernel (mla_fused.cuh).
//
// Config choice uses the shape only (never the index contents):
//   CfgWide  (32-key tiles x3, 1 CTA/SM) while every token's 16-CTA cluster
//            is co-resident (T <= 7 on B200),
//   CfgDense (32-key tiles x2, 2 CTAs/SM) otherwise.
// Any T is correct: clusters beyond the co-resident count simply queue.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <vector>

#include "mla_fused.cuh"

namespace {

constexpr float LOG2E = 1.4426950408889634f;

enum Choice { kWide16 = 0, kDense16 = 1, kDense8 = 2 };

int max_clusters(int choice) {
  static const int n[3] = {
      mla_fused::max_active_clusters<mla_fused::CfgWide, 16>(),
      mla_fused::max_active_clusters<mla_fused::CfgDense, 16>(),
      mla_fused::max_active_clusters<mla_fused::CfgDense, 8>(),
  };
  return n[choice];
}

int pick(int T) {
  if (T <= max_clusters(kWide16)) return kWide16;
  if (max_clusters(kDense16) > 0) return kDense16;
  return kDense8;  // no 16-CTA cluster fits on this GPU
}

void check(const torch::Tensor& q_nope, const torch::Tensor& q_pe, const torch::Tensor& ckv_cache,
           const torch::Tensor& kpe_cache, const torch::Tensor& sparse_indices, const torch::Tensor& out,
           const torch::Tensor& lse) {
  const auto bf16 = at::kBFloat16;
  TORCH_CHECK(q_nope.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(q_nope.scalar_type() == bf16 && q_pe.scalar_type() == bf16 && ckv_cache.scalar_type() == bf16 &&
                  kpe_cache.scalar_type() == bf16 && out.scalar_type() == bf16,
              "q_nope, q_pe, ckv_cache, kpe_cache and out must be bfloat16");
  TORCH_CHECK(sparse_indices.scalar_type() == at::kInt, "sparse_indices must be int32");
  TORCH_CHECK(lse.scalar_type() == at::kFloat, "lse must be float32");
  const int64_t T = q_nope.size(0);
  TORCH_CHECK(q_nope.dim() == 3 && q_nope.size(1) == mla_fused::H && q_nope.size(2) == mla_fused::D,
              "q_nope must be [T, 16, 512]");
  TORCH_CHECK(q_pe.dim() == 3 && q_pe.size(0) == T && q_pe.size(1) == mla_fused::H && q_pe.size(2) == mla_fused::DP,
              "q_pe must be [T, 16, 64]");
  TORCH_CHECK(sparse_indices.dim() == 2 && sparse_indices.size(0) == T && sparse_indices.size(1) == mla_fused::TOPK,
              "sparse_indices must be [T, 2048]");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == T && out.size(1) == mla_fused::H && out.size(2) == mla_fused::D,
              "out must be [T, 16, 512]");
  TORCH_CHECK(lse.dim() == 2 && lse.size(0) == T && lse.size(1) == mla_fused::H, "lse must be [T, 16]");
  TORCH_CHECK(ckv_cache.size(-1) == mla_fused::D && kpe_cache.size(-1) == mla_fused::DP &&
                  ckv_cache.numel() / mla_fused::D == kpe_cache.numel() / mla_fused::DP,
              "ckv_cache / kpe_cache must be [..., 512] / [..., 64] with matching rows");
  TORCH_CHECK(q_nope.is_contiguous() && q_pe.is_contiguous() && ckv_cache.is_contiguous() &&
                  kpe_cache.is_contiguous() && sparse_indices.is_contiguous() && out.is_contiguous() &&
                  lse.is_contiguous(),
              "all tensors must be contiguous");
}

void launch(int choice, torch::Tensor q_nope, torch::Tensor q_pe, torch::Tensor ckv_cache, torch::Tensor kpe_cache,
            torch::Tensor sparse_indices, double sm_scale, torch::Tensor out, torch::Tensor lse) {
  check(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse);
  const int T = static_cast<int>(q_nope.size(0));
  if (T == 0) return;
  const auto* qn = static_cast<const __nv_bfloat16*>(q_nope.data_ptr());
  const auto* qp = static_cast<const __nv_bfloat16*>(q_pe.data_ptr());
  const auto* ck = static_cast<const __nv_bfloat16*>(ckv_cache.data_ptr());
  const auto* kp = static_cast<const __nv_bfloat16*>(kpe_cache.data_ptr());
  const auto* si = static_cast<const int32_t*>(sparse_indices.data_ptr());
  auto* o = static_cast<__nv_bfloat16*>(out.data_ptr());
  auto* l = static_cast<float*>(lse.data_ptr());
  const int64_t n_kv = ckv_cache.numel() / mla_fused::D;
  const float sm_log2e = static_cast<float>(sm_scale) * LOG2E;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaError_t err;
  switch (choice) {
    case kWide16:
      err = mla_fused::launch<mla_fused::CfgWide, 16>(T, qn, qp, ck, kp, si, sm_log2e, o, l, n_kv, stream);
      break;
    case kDense16:
      err = mla_fused::launch<mla_fused::CfgDense, 16>(T, qn, qp, ck, kp, si, sm_log2e, o, l, n_kv, stream);
      break;
    default:
      err = mla_fused::launch<mla_fused::CfgDense, 8>(T, qn, qp, ck, kp, si, sm_log2e, o, l, n_kv, stream);
      break;
  }
  TORCH_CHECK(err == cudaSuccess, "mla_fused launch failed: ", cudaGetErrorString(err));
}

void run(torch::Tensor q_nope, torch::Tensor q_pe, torch::Tensor ckv_cache, torch::Tensor kpe_cache,
         torch::Tensor sparse_indices, double sm_scale, torch::Tensor out, torch::Tensor lse) {
  launch(pick(static_cast<int>(q_nope.size(0))), q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, out,
         lse);
}

// Fixed choice (benchmarking): 0 = wide/G16, 1 = dense/G16, 2 = dense/G8.
void run_choice(torch::Tensor q_nope, torch::Tensor q_pe, torch::Tensor ckv_cache, torch::Tensor kpe_cache,
                torch::Tensor sparse_indices, double sm_scale, torch::Tensor out, torch::Tensor lse,
                int64_t choice) {
  TORCH_CHECK(choice >= 0 && choice <= 2, "choice must be 0, 1 or 2");
  launch(static_cast<int>(choice), q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, out, lse);
}

// Max co-resident clusters per choice, then dynamic smem bytes per choice.
std::vector<int64_t> info() {
  return {max_clusters(kWide16),
          max_clusters(kDense16),
          max_clusters(kDense8),
          static_cast<int64_t>(mla_fused::Smem<mla_fused::CfgWide, 16>::total),
          static_cast<int64_t>(mla_fused::Smem<mla_fused::CfgDense, 16>::total),
          static_cast<int64_t>(mla_fused::Smem<mla_fused::CfgDense, 8>::total)};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "DSA sparse MLA, single-launch cluster kernel (B200 / sm_100a)");
  m.def("run_choice", &run_choice, "same kernel with a fixed config (0 wide/G16, 1 dense/G16, 2 dense/G8)");
  m.def("info", &info, "max co-resident clusters and smem bytes per config");
}
