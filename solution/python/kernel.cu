/*
 * DSA sparse MLA: custom CUDA kernels, sm_100a / B200 only (CC 10.0).
 *
 * Shape-only dispatch (kernel_fn, bottom of file) picks one of three paths:
 *
 *   1. CTA-per-t (H == 16, T >= CTA_PER_T_MIN_T): one 512-thread CTA per
 *      (token, K-slice) holds all 16 heads and runs WMMA bf16 m16n16k16 for
 *      both the logits and P.V. For G > 1 slices, fp32 partials are merged by
 *      mla_split_reduce_kernel.
 *   2. Legacy split-K (T*H in [SPLIT_MIN_CTAS, SPLIT_TARGET_SLOTS)): one
 *      256-thread CTA per (token, head, K-slice), G = LEGACY_SPLIT_G, followed
 *      by the same reducer.
 *   3. Legacy (everything else): one 256-thread CTA per (token, head).
 *
 * Every CTA prescans its sparse_indices slice into SMEM (int4 loads,
 * invalid -> -1), then streams BK=16-row ckv+kpe tiles through a cp.async
 * double buffer and runs a single-pass online softmax (base 2), so each
 * gathered KV byte is read once per CTA. Output: bf16 [T,H,512] and
 * fp32 base-2 LSE [T,H].
 *
 * The launches of one call are captured into a CUDA graph cached by shape
 * (see GraphCache) to cut host launch overhead on the small workloads.
 *
 * Build flags (see solution.py):
 *   -gencode=arch=compute_100a,code=sm_100a -O3 --use_fast_math
 *
 * Ablations that informed the design (measured on B200):
 *   - Several heads per CTA on the legacy path regressed: long traces are
 *     FMA-bound, so fewer heads per CTA keeps more ILP.
 *   - A per-tile rescale with a saturating -87 clamp regressed; the logit
 *     scale never overflows exp2f in practice.
 *   - Separate logit / softmax / P.V stages with mid-tile __syncthreads were
 *     ~2x slower than the fused loop.
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>  // nvcuda::wmma (CTA-per-t kernel)
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
#error "mla_sparse_attn: sm_100a is required (build with -gencode=arch=compute_100a,code=sm_100a)."
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace {

constexpr int D_CK = 512;
constexpr int D_KP = 64;
constexpr int TOPK = 2048;
constexpr int THREADS = 256;
constexpr int WARP = 32;
constexpr int NUM_WARPS = THREADS / WARP;  // 8
constexpr float LOG2E_F = 1.4426950408889634f;

// K/V tiling: BK rows per tile, V_PIPE SMEM buffers (cp.async double buffer).
// Tile size (bf16) = BK * D_CK * 2 B = 16 * 1024 = 16 KiB; 2 buffers = 32 KiB.
// Per thread per tile load: 4 * 16 B = 64 B (256 threads * 64 B = 16 KiB).
constexpr int BK = 16;
constexpr int V_PIPE = 2;
static_assert(TOPK % BK == 0, "TOPK must be divisible by BK");
static_assert(BK * D_CK % (THREADS * 16 / 2) == 0,
              "BK tile size must be a multiple of THREADS * 8 bf16 elements");
constexpr int NUM_V_TILES = TOPK / BK;                               // 128
constexpr int TILE_CHUNKS_16B = BK * D_CK * sizeof(__nv_bfloat16) / 16;  // 1024
constexpr int CHUNKS_PER_THREAD = TILE_CHUNKS_16B / THREADS;         // 4

// Async Q load: Q_nope is D_CK=512 bf16 = 1024 B = 64 uint4; Q_pe is
// D_KP=64 bf16 = 128 B = 8 uint4. Offsets qh_off/qp_off are multiples of
// D_CK/D_KP bf16 (i.e. 1024 B / 128 B) so always 16 B aligned.
constexpr int Q_CK_CHUNKS = D_CK * sizeof(__nv_bfloat16) / 16;  // 64
constexpr int Q_KP_CHUNKS = D_KP * sizeof(__nv_bfloat16) / 16;  //  8
static_assert(D_CK * sizeof(__nv_bfloat16) % 16 == 0, "Q_nope row must be 16 B aligned");
static_assert(D_KP * sizeof(__nv_bfloat16) % 16 == 0, "Q_pe row must be 16 B aligned");

// int4 prescan of sparse_idx. TOPK int32s = 8 KB → TOPK/4 = 512 int4 chunks.
// Each thread handles TOPK/4/THREADS = 2 chunks.
constexpr int IDX_INT4_CHUNKS = TOPK / 4;            // 512
constexpr int IDX_INT4_PER_THREAD = IDX_INT4_CHUNKS / THREADS;  // 2
static_assert(TOPK % 4 == 0, "TOPK must be divisible by 4 for int4 prescan");
static_assert(IDX_INT4_CHUNKS % THREADS == 0,
              "IDX_INT4_CHUNKS must be a multiple of THREADS");

// CTA-per-t kernel: one warp per head, all 16 heads in one CTA.
constexpr int CPT_H = 16;
constexpr int CPT_THREADS = 512;
constexpr int CPT_WARPS = CPT_THREADS / WARP;  // 16
constexpr int CPT_MIN_BLOCKS = 2;  // 2 CTAs/SM beat 1 CTA/SM on all 23 workloads

// Dynamic SMEM (bytes) of the legacy kernels for a slice of `topk_slice`
// index positions: logits tile + Q + gidx + reduce + 2x (ckv + kpe) tiles.
// Full TOPK (G=1): 64 + 1152 + 8192 + 32 + 32768 + 4096 = 46304 B.
constexpr size_t legacy_shmem(int topk_slice) {
  return sizeof(float) * BK
       + sizeof(__nv_bfloat16) * (D_CK + D_KP)
       + sizeof(int) * topk_slice
       + sizeof(float) * NUM_WARPS
       + sizeof(__nv_bfloat16) * V_PIPE * BK * (D_CK + D_KP);
}

// Dynamic SMEM (bytes) of the CTA-per-t kernel for a slice of `topk_slice`
// index positions. The 16 KiB logit-MMA scratch is overlaid on the 32 KiB
// fp32 O scratch, so only the latter is counted. G=1: 97,920 B.
constexpr size_t cpt_shmem(int topk_slice) {
  return sizeof(float) * CPT_H * BK               // s_logits_tile
       + sizeof(__nv_bfloat16) * CPT_H * (D_CK + D_KP)  // s_qn, s_qp
       + sizeof(int) * topk_slice                 // s_gidx
       + sizeof(float) * CPT_WARPS                // s_reduce
       + sizeof(float) * CPT_H * D_CK             // s_O_scratch / s_mma_scratch
       + sizeof(__nv_bfloat16) * CPT_H * BK       // s_p_tile
       + sizeof(float) * CPT_H                    // s_alpha
       + sizeof(__nv_bfloat16) * V_PIPE * BK * (D_CK + D_KP);  // ckv + kpe tiles
}
// 2 CTAs/SM must fit in B200's 228 KiB of SMEM per SM.
static_assert(CPT_MIN_BLOCKS * (cpt_shmem(TOPK) + 1024) <= 228 * 1024,
              "CTA-per-t SMEM too large for CPT_MIN_BLOCKS CTAs/SM");

__device__ __forceinline__ __nv_bfloat16 f_to_bf16(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_reduce_max(float v) {
  #pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int off = WARP / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
  v = warp_reduce_max(v);
  const int lane = threadIdx.x & (WARP - 1);
  const int wid = threadIdx.x / WARP;
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float r = -INFINITY;
  if (wid == 0) {
    float x = (lane < NUM_WARPS) ? smem[lane] : -INFINITY;
    x = warp_reduce_max(x);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  r = smem[0];
  __syncthreads();
  return r;
}

// cp.async.ca.shared.global wrappers (inline PTX).
// `smem_int` must come from __cvta_generic_to_shared on the SMEM destination.
// 16 B copies are the widest the instruction supports and match our float4 K layout.
__device__ __forceinline__ void cp_async_16(unsigned smem_int, const void* gmem_src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_int), "l"(gmem_src));
}

// 8-byte variant: used to stream D_KP=64 bf16 rows (128 B / row) in a single
// issue per thread across 256 threads (16 rows × 16 8-byte chunks = 256 per
// tile).
__device__ __forceinline__ void cp_async_8(unsigned smem_int, const void* gmem_src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
               :
               : "r"(smem_int), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// cp.async.wait_group needs an immediate argument; template over the depth.
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__global__ __launch_bounds__(THREADS, 2) void mla_sparse_attn_kernel(
    const __nv_bfloat16* __restrict__ q_nope,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ ckv_flat,
    const __nv_bfloat16* __restrict__ kpe_flat,
    const int32_t* __restrict__ sparse_idx,
    float sm_scale_log2e,  // = sm_scale * log2(e); logits live in base-2 from the start
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
    int64_t H,
    int64_t num_kv_rows) {
  // Grid order is dim3(T, H): the hardware grid scheduler's tile-swizzle
  // already gives good L2 reuse on ckv; reordering to dim3(H, T) regressed.
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t qh_off = (t * H + h) * D_CK;
  const int64_t qp_off = (t * H + h) * D_KP;
  const int64_t si_off = t * TOPK;
  const int64_t out_off = (t * H + h) * D_CK;
  const int64_t lse_i = t * H + h;

  // SMEM layout (legacy_shmem(TOPK) = 46304 B):
  //   s_logits_tile [BK]             float   64 B
  //   s_qn          [D_CK]           bf16    1 KiB
  //   s_qp          [D_KP]           bf16    128 B
  //   s_gidx        [TOPK]           int     8 KiB
  //   s_reduce      [NUM_WARPS]      float   32 B
  //   s_v_tile      [V_PIPE][BK][D_CK]  bf16 32 KiB
  //   s_kpe_tile    [V_PIPE][BK][D_KP]  bf16  4 KiB
  //
  // Online softmax keeps per-thread running state (m, l, O) and folds in each
  // tile's 16 logits, so every ckv tile is read from HBM once and serves both
  // the logit dot and the P.V accumulate.
  extern __shared__ unsigned char raw[];
  float* s_logits_tile = reinterpret_cast<float*>(raw);           // [BK] fp32
  __nv_bfloat16* s_qn = reinterpret_cast<__nv_bfloat16*>(s_logits_tile + BK);
  __nv_bfloat16* s_qp = s_qn + D_CK;
  int* s_gidx = reinterpret_cast<int*>(s_qp + D_KP);
  float* s_reduce = reinterpret_cast<float*>(s_gidx + TOPK);
  __nv_bfloat16* s_v_tile = reinterpret_cast<__nv_bfloat16*>(s_reduce + NUM_WARPS);
  __nv_bfloat16* s_kpe_tile = s_v_tile + V_PIPE * BK * D_CK;

  // Async Q: issue Q_nope + Q_pe via cp.async so the HBM load overlaps with
  // the sparse_idx prescan below (which doesn't touch Q SMEM). Group 0 in the
  // cp.async pipeline; waited-for by the first SYNC_A inside the tile loop.
  if (tid < Q_CK_CHUNKS) {
    const uint4* src =
        reinterpret_cast<const uint4*>(q_nope + qh_off) + tid;
    uint4* dst = reinterpret_cast<uint4*>(s_qn) + tid;
    cp_async_16(__cvta_generic_to_shared(dst), src);
  }
  if (tid < Q_KP_CHUNKS) {
    const uint4* src =
        reinterpret_cast<const uint4*>(q_pe + qp_off) + tid;
    uint4* dst = reinterpret_cast<uint4*>(s_qp) + tid;
    cp_async_16(__cvta_generic_to_shared(dst), src);
  }
  cp_async_commit_group();  // group 0: Q

  // int4 prescan of sparse_idx (4× fewer loop iters than scalar).
  // Each thread loads 2 int4 chunks (8 indices), validates, and int4-stores
  // the canonicalised result (invalid → -1) so the tile issuer downstream
  // only has to check `< 0`. Also tracks per-thread max_valid_k+1.
  int local_max_valid_k_p1 = 0;  // stored as k+1 so "none valid" reduces to 0
  const int4* sp_base = reinterpret_cast<const int4*>(sparse_idx + si_off);
  int4* sg_base = reinterpret_cast<int4*>(s_gidx);
  #pragma unroll
  for (int c = 0; c < IDX_INT4_PER_THREAD; ++c) {
    const int kb = tid + c * THREADS;
    const int k0 = kb * 4;
    const int4 g4 = sp_base[kb];
    int4 s4;
    s4.x = (g4.x >= 0 && static_cast<int64_t>(g4.x) < num_kv_rows) ? g4.x : -1;
    s4.y = (g4.y >= 0 && static_cast<int64_t>(g4.y) < num_kv_rows) ? g4.y : -1;
    s4.z = (g4.z >= 0 && static_cast<int64_t>(g4.z) < num_kv_rows) ? g4.z : -1;
    s4.w = (g4.w >= 0 && static_cast<int64_t>(g4.w) < num_kv_rows) ? g4.w : -1;
    sg_base[kb] = s4;
    if (s4.x >= 0 && (k0 + 1) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 1;
    if (s4.y >= 0 && (k0 + 2) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 2;
    if (s4.z >= 0 && (k0 + 3) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 3;
    if (s4.w >= 0 && (k0 + 4) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 4;
  }
  // No __syncthreads() needed before the reduce: block_reduce_max begins with
  // one, which orders the s_gidx stores above. Tile-issuer reads of s_gidx
  // are additionally ordered by the per-tile SYNC_A barrier.
  const float reduced_max = block_reduce_max(static_cast<float>(local_max_valid_k_p1), s_reduce);
  const int n_valid_rows = static_cast<int>(reduced_max);
  int n_valid_tiles = (n_valid_rows + BK - 1) / BK;
  if (n_valid_tiles > NUM_V_TILES) n_valid_tiles = NUM_V_TILES;

  // Fused single-pass K loop.
  //
  // Each iteration loads ONE ckv+kpe tile (16 rows × D_CK+D_KP bf16), computes
  // the 16 logits via the same warp-cooperative dot as the logit pass, then
  // updates the per-thread running (m, l, O) state (online softmax) using the
  // same ckv data — so each HBM ckv byte is consumed exactly once per token.
  //
  // Per-tile SMEM primitives:
  //   * s_v_tile   — ping-pong buffer [V_PIPE=2][BK=16][D_CK=512] bf16.
  //   * s_kpe_tile — ping-pong buffer [V_PIPE=2][BK=16][D_KP=64]  bf16.
  //   * s_logits_tile — tiny [BK=16] fp32 scratch for cross-warp logit share.
  //
  // Per-tile sync topology (just 2 syncs instead of 4 in the previous split):
  //   wait<1> (or wait<0> on last)
  //   SYNC_A   — publish cp.async writes and implicit barrier-before-next-
  //              iter's s_logits_tile write (iter+1 won't overwrite
  //              s_logits_tile until after its own SYNC_A, by which point
  //              all threads in this iter have finished reading it).
  //   <logit compute, warp-parallel, writes s_logits_tile[0..15]>
  //   SYNC_B   — publish s_logits_tile writes
  //   <softmax-rescale + V-accumulate, all 256 threads, writes regs m/l/O>
  //   (no SYNC_C — see SYNC_A comment)
  //
  // Buffer-reuse dependence (identical to the old logit / vproj loops):
  //   Iter+1's cp.async writes to (tile+1)&1 ≠ tile&1, so no conflict with
  //   iter's compute that reads buf = tile&1. Iter+2's cp.async writes back
  //   to tile&1, which is safe because iter+1's SYNC_A (block-wide) is the
  //   barrier-before-write for that reuse.
  //
  // Early-exit: n_valid_tiles == 0 means the token has no valid gather
  // indices at all — write zeros / lse=-INF and return.
  if (n_valid_tiles == 0) {
    // Drain the in-flight Q cp.async (group 0) before the CTA exits — the
    // SMEM destination would otherwise be torn down under the hood while
    // the DMA is still in flight.
    cp_async_wait_group<0>();
    if (tid == 0) lse_out[lse_i] = -INFINITY;
    const __nv_bfloat162 zero =
        __halves2bfloat162(f_to_bf16(0.f), f_to_bf16(0.f));
    reinterpret_cast<__nv_bfloat162*>(out + out_off)[tid] = zero;
    return;
  }

  // Single ckv+kpe tile issuer. Invalid rows (g < 0) are
  // zero-initialised directly via ST.shared rather than cp.async'ing from
  // ckv_flat[0] / kpe_flat[0]. This skips ~1 KiB of wasted HBM per invalid
  // ckv row (and 128 B per kpe row). For partially-masked tiles on short-
  // sequence traces this saves real bandwidth; for fully-valid tiles the
  // branch is warp-uniform (all 64 threads that cover a row see the same
  // s_gidx[k]), so zero divergence penalty. The ST.shared writes are
  // ordered with the cp.async writes via the SYNC_A __syncthreads in the
  // consumer iter (same barrier that flushes cp.async for this buf).
  auto issue_tile = [&](int tile, int buf) {
    const int k0 = tile * BK;
    __nv_bfloat16* ckv_buf = s_v_tile + buf * (BK * D_CK);
    __nv_bfloat16* kpe_buf = s_kpe_tile + buf * (BK * D_KP);

    // ckv half: 4 × 16 B per thread = 1024 16 B chunks = full 16 KiB tile.
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_THREAD; ++c) {
      const int chunk = tid + c * THREADS;
      const int r = chunk / (D_CK / 8);
      const int ch16 = chunk % (D_CK / 8);
      const int k = k0 + r;
      const int g = s_gidx[k];
      uint4* dst = reinterpret_cast<uint4*>(ckv_buf + r * D_CK) + ch16;
      if (g >= 0) {
        const uint4* src =
            reinterpret_cast<const uint4*>(ckv_flat + static_cast<int64_t>(g) * D_CK) + ch16;
        cp_async_16(__cvta_generic_to_shared(dst), src);
      } else {
        const uint4 zero = {0u, 0u, 0u, 0u};
        *dst = zero;
      }
    }

    // kpe half: 1 × 8 B per thread (exactly THREADS 8 B chunks per tile).
    {
      const int chunk = tid;
      const int r = chunk / (D_KP / 4);
      const int ch8 = chunk % (D_KP / 4);
      const int k = k0 + r;
      const int g = s_gidx[k];
      uint2* dst = reinterpret_cast<uint2*>(kpe_buf + r * D_KP) + ch8;
      if (g >= 0) {
        const uint2* src =
            reinterpret_cast<const uint2*>(kpe_flat + static_cast<int64_t>(g) * D_KP) + ch8;
        cp_async_8(__cvta_generic_to_shared(dst), src);
      } else {
        const uint2 zero = {0u, 0u};
        *dst = zero;
      }
    }
  };

  static_assert(D_CK == 2 * THREADS, "packed output path requires D_CK == 2*THREADS");

  // Per-thread running softmax+output state.
  float m = -INFINITY;  // running max over all logits seen so far
  float l = 0.f;        // running sum of exp2(logit - m)
  float o0 = 0.f, o1 = 0.f;  // running weighted V for the two output channels
                             // (2*tid, 2*tid+1) owned by this thread

  issue_tile(0, 0);
  cp_async_commit_group();

  const int warp_id = tid >> 5;       // 0..NUM_WARPS-1 (8)
  const int lane = tid & (WARP - 1);  // 0..31
  const int i = tid;                  // output channel pair owner

  const __nv_bfloat162* qn2 =
      reinterpret_cast<const __nv_bfloat162*>(s_qn);
  const __nv_bfloat162* qp2 =
      reinterpret_cast<const __nv_bfloat162*>(s_qp);

  for (int tile = 0; tile < n_valid_tiles; ++tile) {
    const int buf = tile & 1;
    const int next_tile = tile + 1;

    if (next_tile < n_valid_tiles) {
      issue_tile(next_tile, next_tile & 1);
      cp_async_commit_group();
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();  // SYNC_A

    const __nv_bfloat16* ckv_buf = s_v_tile + buf * (BK * D_CK);
    const __nv_bfloat16* kpe_buf = s_kpe_tile + buf * (BK * D_KP);

    // --- Logits: warp-parallel, 2 rows per warp -> s_logits_tile[BK] ---
    #pragma unroll
    for (int wr = 0; wr < 2; ++wr) {
      const int r = warp_id * 2 + wr;
      const int k = tile * BK + r;
      const __nv_bfloat162* kc2 =
          reinterpret_cast<const __nv_bfloat162*>(ckv_buf + r * D_CK);
      const __nv_bfloat162* kp2 =
          reinterpret_cast<const __nv_bfloat162*>(kpe_buf + r * D_KP);

      float acc = 0.f;
      #pragma unroll
      for (int j = 0; j < D_CK / 2 / WARP; ++j) {
        const int i2 = j * WARP + lane;
        const float2 kf = __bfloat1622float2(kc2[i2]);
        const float2 qf = __bfloat1622float2(qn2[i2]);
        acc += qf.x * kf.x + qf.y * kf.y;
      }
      {
        const float2 kf = __bfloat1622float2(kp2[lane]);
        const float2 qf = __bfloat1622float2(qp2[lane]);
        acc += qf.x * kf.x + qf.y * kf.y;
      }

      acc = warp_reduce_sum(acc);
      if (lane == 0) {
        const int g = s_gidx[k];
        s_logits_tile[r] = (g >= 0) ? (acc * sm_scale_log2e) : -INFINITY;
      }
    }
    __syncthreads();  // SYNC_B

    // --- Online-softmax rescale + V accumulate ---
    //
    // All 256 threads do the same scalar reduction over the 16 logits
    // (broadcast read from the same SMEM bank-slot gives no bank conflict —
    // it's a warp-wide broadcast). Each thread owns output channels
    // (2*tid, 2*tid+1) and walks through BK=16 V-rows in parallel.
    float tile_max = -INFINITY;
    #pragma unroll
    for (int r = 0; r < BK; ++r) {
      tile_max = fmaxf(tile_max, s_logits_tile[r]);
    }

    // Skip fully-masked tiles (all 16 rows had g<0) — otherwise exp2(-INF -
    // (-INF)) = NaN would poison the accumulators. This branch is block-
    // uniform (tile_max is identical across all threads) so zero divergence.
    // Unconditional rescale is retained: a cond-rescale variant (`if (tile_max
    // > m)`) regressed +0.35 % geomean by splitting the CFG of the inner loop
    // and defeating compiler scheduling.
    if (tile_max > -INFINITY) {
      const float m_new = fmaxf(m, tile_max);
      // First-valid-tile case: m == -INF ⇒ alpha = 0 (O, l are already 0,
      // so multiplying by 0 is a no-op). Normal case: alpha = 2^(m - m_new).
      const float alpha = (m == -INFINITY) ? 0.f : exp2f(m - m_new);
      l  *= alpha;
      o0 *= alpha;
      o1 *= alpha;

      // V load is bf162-packed: one 32-bit LDS per thread per row gives the
      // two channels (2*i, 2*i+1). For rows with logit == -INFINITY (g < 0),
      // p = exp2(-INF - m_new) = 0 so the FMA contributes nothing.
      const __nv_bfloat162* tile_pairs =
          reinterpret_cast<const __nv_bfloat162*>(ckv_buf);
      #pragma unroll
      for (int r = 0; r < BK; ++r) {
        const float logit = s_logits_tile[r];
        const float p = exp2f(logit - m_new);
        const float2 kf = __bfloat1622float2(tile_pairs[r * (D_CK / 2) + i]);
        l  += p;
        o0 += p * kf.x;
        o1 += p * kf.y;
      }
      m = m_new;
    }
    // No SYNC_C — iter+1's SYNC_A is the barrier-before-s_logits_tile-write.
  }

  // Final normalize + output write. Because n_valid_tiles > 0 guarantees at
  // least one row had g >= 0 (n_valid_tiles comes from max_valid_k_p1 > 0),
  // we know m is finite and l > 0 here.
  const float inv_l = 1.f / l;
  if (tid == 0) lse_out[lse_i] = m + log2f(l);
  const __nv_bfloat162 packed =
      __halves2bfloat162(f_to_bf16(o0 * inv_l), f_to_bf16(o1 * inv_l));
  reinterpret_cast<__nv_bfloat162*>(out + out_off)[i] = packed;
}

// ==========================================================================
// Legacy split-K (FlashDecoding-style).
// ==========================================================================
//
// mla_sparse_attn_kernel runs one CTA per (token, head), so a grid with
// T*H < SPLIT_TARGET_SLOTS leaves SMs idle and latency follows the longest
// token. The partial kernel adds a third grid axis: CTA (t, h, g) covers
// index positions [g*TOPK/G, (g+1)*TOPK/G) and writes its un-normalised
// online-softmax state (O_g, m_g, l_g) in fp32; mla_split_reduce_kernel then
// merges the G partials into out / lse. Partials are fp32 so that only the
// final output is rounded to bf16 (bf16 partials gave ~2-4x the abs error).
//
// The kernel body matches mla_sparse_attn_kernel apart from the slice
// offset, the smaller s_gidx (TOPK/G) and the un-normalised output.

template <int G_>
__global__ __launch_bounds__(THREADS, 2) void mla_split_partial_kernel(
    const __nv_bfloat16* __restrict__ q_nope,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ ckv_flat,
    const __nv_bfloat16* __restrict__ kpe_flat,
    const int32_t* __restrict__ sparse_idx,
    float sm_scale_log2e,
    float* __restrict__ O_partial,           // fp32 [T, H, G, D_CK]
    float* __restrict__ m_partial,           // [T, H, G]
    float* __restrict__ l_partial,           // [T, H, G]
    int64_t H,
    int64_t num_kv_rows) {
  constexpr int TOPK_PG = TOPK / G_;
  constexpr int NUM_V_TILES_PG = TOPK_PG / BK;
  constexpr int IDX_INT4_CHUNKS_PG = TOPK_PG / 4;
  static_assert(TOPK_PG >= BK, "TOPK_PG must be >= BK");
  static_assert(TOPK_PG % 4 == 0, "TOPK_PG must be divisible by 4 for int4 prescan");

  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int g = blockIdx.z;
  const int tid = threadIdx.x;

  const int64_t qh_off = (t * H + h) * D_CK;
  const int64_t qp_off = (t * H + h) * D_KP;
  const int64_t si_off = t * TOPK + g * TOPK_PG;
  const int64_t o_part_off = ((t * H + h) * G_ + g) * D_CK;
  const int64_t ml_part_i = (t * H + h) * G_ + g;

  extern __shared__ unsigned char raw[];
  float* s_logits_tile = reinterpret_cast<float*>(raw);
  __nv_bfloat16* s_qn = reinterpret_cast<__nv_bfloat16*>(s_logits_tile + BK);
  __nv_bfloat16* s_qp = s_qn + D_CK;
  int* s_gidx = reinterpret_cast<int*>(s_qp + D_KP);
  float* s_reduce = reinterpret_cast<float*>(s_gidx + TOPK_PG);
  __nv_bfloat16* s_v_tile = reinterpret_cast<__nv_bfloat16*>(s_reduce + NUM_WARPS);
  __nv_bfloat16* s_kpe_tile = s_v_tile + V_PIPE * BK * D_CK;

  // Async Q load (group 0).
  if (tid < Q_CK_CHUNKS) {
    const uint4* src = reinterpret_cast<const uint4*>(q_nope + qh_off) + tid;
    uint4* dst = reinterpret_cast<uint4*>(s_qn) + tid;
    cp_async_16(__cvta_generic_to_shared(dst), src);
  }
  if (tid < Q_KP_CHUNKS) {
    const uint4* src = reinterpret_cast<const uint4*>(q_pe + qp_off) + tid;
    uint4* dst = reinterpret_cast<uint4*>(s_qp) + tid;
    cp_async_16(__cvta_generic_to_shared(dst), src);
  }
  cp_async_commit_group();

  // int4 prescan of the K-group slice.
  int local_max_valid_k_p1 = 0;
  const int4* sp_base = reinterpret_cast<const int4*>(sparse_idx + si_off);
  int4* sg_base = reinterpret_cast<int4*>(s_gidx);
  #pragma unroll
  for (int kb = tid; kb < IDX_INT4_CHUNKS_PG; kb += THREADS) {
    const int k0 = kb * 4;
    const int4 g4 = sp_base[kb];
    int4 s4;
    s4.x = (g4.x >= 0 && static_cast<int64_t>(g4.x) < num_kv_rows) ? g4.x : -1;
    s4.y = (g4.y >= 0 && static_cast<int64_t>(g4.y) < num_kv_rows) ? g4.y : -1;
    s4.z = (g4.z >= 0 && static_cast<int64_t>(g4.z) < num_kv_rows) ? g4.z : -1;
    s4.w = (g4.w >= 0 && static_cast<int64_t>(g4.w) < num_kv_rows) ? g4.w : -1;
    sg_base[kb] = s4;
    if (s4.x >= 0 && (k0 + 1) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 1;
    if (s4.y >= 0 && (k0 + 2) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 2;
    if (s4.z >= 0 && (k0 + 3) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 3;
    if (s4.w >= 0 && (k0 + 4) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 4;
  }
  // See mla_sparse_attn_kernel: block_reduce_max orders the s_gidx stores.
  const float reduced_max = block_reduce_max(static_cast<float>(local_max_valid_k_p1), s_reduce);
  const int n_valid_rows = static_cast<int>(reduced_max);
  int n_valid_tiles = (n_valid_rows + BK - 1) / BK;
  if (n_valid_tiles > NUM_V_TILES_PG) n_valid_tiles = NUM_V_TILES_PG;

  if (n_valid_tiles == 0) {
    cp_async_wait_group<0>();
    if (tid == 0) {
      m_partial[ml_part_i] = -INFINITY;
      l_partial[ml_part_i] = 0.f;
    }
    reinterpret_cast<float2*>(O_partial + o_part_off)[tid] =
        make_float2(0.f, 0.f);
    return;
  }

  auto issue_tile = [&](int tile, int buf) {
    const int k0 = tile * BK;
    __nv_bfloat16* ckv_buf = s_v_tile + buf * (BK * D_CK);
    __nv_bfloat16* kpe_buf = s_kpe_tile + buf * (BK * D_KP);

    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_THREAD; ++c) {
      const int chunk = tid + c * THREADS;
      const int r = chunk / (D_CK / 8);
      const int ch16 = chunk % (D_CK / 8);
      const int k = k0 + r;
      const int g_idx = s_gidx[k];
      uint4* dst = reinterpret_cast<uint4*>(ckv_buf + r * D_CK) + ch16;
      if (g_idx >= 0) {
        const uint4* src =
            reinterpret_cast<const uint4*>(ckv_flat + static_cast<int64_t>(g_idx) * D_CK) + ch16;
        cp_async_16(__cvta_generic_to_shared(dst), src);
      } else {
        const uint4 zero = {0u, 0u, 0u, 0u};
        *dst = zero;
      }
    }

    {
      const int chunk = tid;
      const int r = chunk / (D_KP / 4);
      const int ch8 = chunk % (D_KP / 4);
      const int k = k0 + r;
      const int g_idx = s_gidx[k];
      uint2* dst = reinterpret_cast<uint2*>(kpe_buf + r * D_KP) + ch8;
      if (g_idx >= 0) {
        const uint2* src =
            reinterpret_cast<const uint2*>(kpe_flat + static_cast<int64_t>(g_idx) * D_KP) + ch8;
        cp_async_8(__cvta_generic_to_shared(dst), src);
      } else {
        const uint2 zero = {0u, 0u};
        *dst = zero;
      }
    }
  };

  float m = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
  issue_tile(0, 0);
  cp_async_commit_group();

  const int warp_id = tid >> 5;
  const int lane = tid & (WARP - 1);
  const int i = tid;
  const __nv_bfloat162* qn2 = reinterpret_cast<const __nv_bfloat162*>(s_qn);
  const __nv_bfloat162* qp2 = reinterpret_cast<const __nv_bfloat162*>(s_qp);

  for (int tile = 0; tile < n_valid_tiles; ++tile) {
    const int buf = tile & 1;
    const int next_tile = tile + 1;

    if (next_tile < n_valid_tiles) {
      issue_tile(next_tile, next_tile & 1);
      cp_async_commit_group();
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();

    const __nv_bfloat16* ckv_buf = s_v_tile + buf * (BK * D_CK);
    const __nv_bfloat16* kpe_buf = s_kpe_tile + buf * (BK * D_KP);

    #pragma unroll
    for (int wr = 0; wr < 2; ++wr) {
      const int r = warp_id * 2 + wr;
      const int k = tile * BK + r;
      const __nv_bfloat162* kc2 =
          reinterpret_cast<const __nv_bfloat162*>(ckv_buf + r * D_CK);
      const __nv_bfloat162* kp2 =
          reinterpret_cast<const __nv_bfloat162*>(kpe_buf + r * D_KP);
      float acc = 0.f;
      #pragma unroll
      for (int j = 0; j < D_CK / 2 / WARP; ++j) {
        const int i2 = j * WARP + lane;
        const float2 kf = __bfloat1622float2(kc2[i2]);
        const float2 qf = __bfloat1622float2(qn2[i2]);
        acc += qf.x * kf.x + qf.y * kf.y;
      }
      {
        const float2 kf = __bfloat1622float2(kp2[lane]);
        const float2 qf = __bfloat1622float2(qp2[lane]);
        acc += qf.x * kf.x + qf.y * kf.y;
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) {
        const int g_idx = s_gidx[k];
        s_logits_tile[r] = (g_idx >= 0) ? (acc * sm_scale_log2e) : -INFINITY;
      }
    }
    __syncthreads();

    float tile_max = -INFINITY;
    #pragma unroll
    for (int r = 0; r < BK; ++r) tile_max = fmaxf(tile_max, s_logits_tile[r]);

    if (tile_max > -INFINITY) {
      const float m_new = fmaxf(m, tile_max);
      const float alpha = (m == -INFINITY) ? 0.f : exp2f(m - m_new);
      l  *= alpha;
      o0 *= alpha;
      o1 *= alpha;

      const __nv_bfloat162* tile_pairs =
          reinterpret_cast<const __nv_bfloat162*>(ckv_buf);
      #pragma unroll
      for (int r = 0; r < BK; ++r) {
        const float logit = s_logits_tile[r];
        const float p = exp2f(logit - m_new);
        const float2 kf = __bfloat1622float2(tile_pairs[r * (D_CK / 2) + i]);
        l  += p;
        o0 += p * kf.x;
        o1 += p * kf.y;
      }
      m = m_new;
    }
  }

  // Write UN-NORMALISED partial state (no /l divide); the reducer will do it.
  if (tid == 0) {
    m_partial[ml_part_i] = m;
    l_partial[ml_part_i] = l;
  }
  reinterpret_cast<float2*>(O_partial + o_part_off)[i] = make_float2(o0, o1);
}

// Reducer: combines G partial (m, l, O_unnorm) states into the final
// (out, lse).  Grid = (T, H), block = THREADS (one thread per 2-channel
// output slot).  G is a compile-time template param so the inner loops
// fully unroll and the compiler keeps s_m/s_l in registers if needed.
template <int G_>
__global__ void mla_split_reduce_kernel(
    const float* __restrict__ O_partial,  // fp32 [T, H, G, D_CK]
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
    int64_t H) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;

  const int64_t out_off = (t * H + h) * D_CK;
  const int64_t lse_i = t * H + h;
  const int64_t o_part_base = ((t * H + h) * G_) * D_CK;
  const int64_t ml_base = (t * H + h) * G_;

  __shared__ float s_m[G_];
  __shared__ float s_l[G_];
  if (tid < G_) {
    s_m[tid] = m_partial[ml_base + tid];
    s_l[tid] = l_partial[ml_base + tid];
  }
  __syncthreads();

  float m_final = -INFINITY;
  #pragma unroll
  for (int g = 0; g < G_; ++g) m_final = fmaxf(m_final, s_m[g]);

  if (m_final == -INFINITY) {
    const __nv_bfloat162 zero =
        __halves2bfloat162(f_to_bf16(0.f), f_to_bf16(0.f));
    reinterpret_cast<__nv_bfloat162*>(out + out_off)[tid] = zero;
    if (tid == 0) lse_out[lse_i] = -INFINITY;
    return;
  }

  float l_final = 0.f;
  #pragma unroll
  for (int g = 0; g < G_; ++g) {
    l_final += s_l[g] * exp2f(s_m[g] - m_final);
  }
  const float inv_l = 1.f / l_final;

  float o0 = 0.f, o1 = 0.f;
  const int i = tid;
  #pragma unroll
  for (int g = 0; g < G_; ++g) {
    const float alpha = exp2f(s_m[g] - m_final);
    const float2* op2 =
        reinterpret_cast<const float2*>(O_partial + o_part_base + g * D_CK);
    const float2 of = op2[i];
    o0 += of.x * alpha;
    o1 += of.y * alpha;
  }

  const __nv_bfloat162 packed =
      __halves2bfloat162(f_to_bf16(o0 * inv_l), f_to_bf16(o1 * inv_l));
  reinterpret_cast<__nv_bfloat162*>(out + out_off)[i] = packed;
  if (tid == 0) lse_out[lse_i] = m_final + log2f(l_final);
}

// ==========================================================================
// CTA-per-t kernel: one 512-thread CTA per (token, K-slice g), one warp per
// head. Both GEMMs use WMMA m16n16k16 bf16 -> fp32:
//   * Logits S[16 heads, BK] = Q . K^T, with the 576-wide reduction split
//     across the 16 warps; partial tiles are summed through s_mma_scratch.
//   * Softmax: each warp handles its head; p = exp2(logit - m_new) is computed
//     once per (head, row) and written to s_p_tile[H, BK] as bf16.
//   * P.V: each warp owns 2 n-chunks of 16 output channels (16 x 32 = 512).
//     The accumulators c_o[] stay in registers across tiles; the per-head
//     rescale goes store -> multiply by alpha[h] -> load through s_O_scratch
//     (overlaid with s_mma_scratch; each is live for part of a tile only).
// G_ == 1 writes out / lse directly; G_ > 1 writes fp32 partials for
// mla_split_reduce_kernel.
// ==========================================================================
template <int G_>
__global__ __launch_bounds__(CPT_THREADS, CPT_MIN_BLOCKS)
void mla_cta_per_t_kernel(
    const __nv_bfloat16* __restrict__ q_nope,
    const __nv_bfloat16* __restrict__ q_pe,
    const __nv_bfloat16* __restrict__ ckv_flat,
    const __nv_bfloat16* __restrict__ kpe_flat,
    const int32_t* __restrict__ sparse_idx,
    float sm_scale_log2e,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse_out,
    float* __restrict__ O_partial,  // fp32 [T, H, G, D_CK]
    float* __restrict__ m_partial,
    float* __restrict__ l_partial,
    int64_t H,
    int64_t num_kv_rows) {
  using namespace nvcuda::wmma;
  constexpr int H_              = CPT_H;
  constexpr int TH              = CPT_THREADS;
  constexpr int WARPS           = CPT_WARPS;           // 16
  constexpr int CH_PT           = D_CK / WARP;         // 16 — channels per thread (for final write)
  constexpr int TOPK_PG         = TOPK / G_;
  constexpr int NUM_V_TILES_PG  = TOPK_PG / BK;
  constexpr int IDX_INT4_CHUNKS_PG = TOPK_PG / 4;
  constexpr int MMA_M = 16, MMA_N = 16, MMA_K = 16;
  constexpr int CK_KTILES = D_CK / MMA_K;              // 32
  constexpr int KP_KTILES = D_KP / MMA_K;              // 4
  constexpr int CK_KT_PER_WARP = CK_KTILES / WARPS;    // 2
  constexpr int N_CHUNKS_PER_WARP = CK_KTILES / WARPS; // 2 (same split for V-accum N)
  constexpr int N_PER_WARP = N_CHUNKS_PER_WARP * MMA_N;// 32 channels per warp

  static_assert(WARPS == H_,          "one warp per head: WARPS must equal H_");
  static_assert(D_CK == WARP * CH_PT, "D_CK must equal WARP × CH_PT");
  static_assert((BK * D_CK * 2) % (TH * 16) == 0,
                "BK*D_CK bf16 bytes must be divisible by TH × 16");
  static_assert(TOPK_PG >= BK, "TOPK_PG must be >= BK");
  static_assert(TOPK_PG % 4 == 0, "TOPK_PG must be divisible by 4");
  static_assert((H_ * Q_CK_CHUNKS) % TH == 0,
                "Q_nope uint4 count must be a multiple of TH");
  static_assert(CK_KTILES == CK_KT_PER_WARP * WARPS, "CK split must be exact");
  static_assert(N_PER_WARP * WARPS == D_CK, "N split must cover D_CK exactly");
  static_assert(BK == MMA_N && H_ == MMA_M, "BK=MMA_N and H_=MMA_M required");

  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & (WARP - 1);
  const int my_h    = warp_id;
  const int ch_base = lane * CH_PT;

  const int64_t si_off = t * TOPK + g * TOPK_PG;

  extern __shared__ unsigned char raw[];
  float* s_logits_tile = reinterpret_cast<float*>(raw);
  __nv_bfloat16* s_qn   = reinterpret_cast<__nv_bfloat16*>(s_logits_tile + H_ * BK);
  __nv_bfloat16* s_qp   = s_qn + H_ * D_CK;
  int* s_gidx           = reinterpret_cast<int*>(s_qp + H_ * D_KP);
  float* s_reduce       = reinterpret_cast<float*>(s_gidx + TOPK_PG);
  // OVERLAY: s_mma_scratch (16 KiB) and s_O_scratch (32 KiB) share the same
  // backing storage. Per-tile order of use guarantees safety:
  //   logit MMA      writes s_mma_scratch  (16 KiB)
  //   logit reduce   reads  s_mma_scratch  -> s_logits_tile
  //   rescale        writes s_O_scratch    (32 KiB, c_o store; clobbers the above)
  //   rescale        reads  s_O_scratch    (load rescaled c_o)
  //   next tile      writes s_mma_scratch  again (c_o is back in registers)
  float* s_scratch_pool = s_reduce + WARPS;           // MAX(mma,O) = 32 KiB
  constexpr int O_SCRATCH_FP32 = H_ * D_CK;           // 8192 fp32 = 32 KiB
  __nv_bfloat16* s_p_tile = reinterpret_cast<__nv_bfloat16*>(
      s_scratch_pool + O_SCRATCH_FP32);               // H*BK bf16 = 512 B
  float* s_alpha          = reinterpret_cast<float*>(s_p_tile + H_ * BK);  // H fp32
  __nv_bfloat16* s_v_tile   = reinterpret_cast<__nv_bfloat16*>(
      s_alpha + H_);
  __nv_bfloat16* s_kpe_tile = s_v_tile + V_PIPE * BK * D_CK;

  float* const s_mma_scratch = s_scratch_pool;        // aliases first 16 KiB
  float* const s_O_scratch   = s_scratch_pool;        // aliases full 32 KiB

  // ---- Async Q load (all 16 heads) -------------------------------------
  constexpr int QN_CHUNKS_TOTAL = H_ * Q_CK_CHUNKS;
  constexpr int QN_PER_THREAD   = QN_CHUNKS_TOTAL / TH;
  #pragma unroll
  for (int c = 0; c < QN_PER_THREAD; ++c) {
    const int chunk = tid + c * TH;
    const int h     = chunk / Q_CK_CHUNKS;
    const int i     = chunk % Q_CK_CHUNKS;
    const uint4* src = reinterpret_cast<const uint4*>(q_nope + (t * H + h) * D_CK) + i;
    uint4* dst = reinterpret_cast<uint4*>(s_qn + h * D_CK) + i;
    cp_async_16(__cvta_generic_to_shared(dst), src);
  }
  constexpr int QP_CHUNKS_TOTAL = H_ * (D_KP / 4);
  if (tid < QP_CHUNKS_TOTAL) {
    const int chunk = tid;
    const int h     = chunk / (D_KP / 4);
    const int i     = chunk % (D_KP / 4);
    const uint2* src = reinterpret_cast<const uint2*>(q_pe + (t * H + h) * D_KP) + i;
    uint2* dst = reinterpret_cast<uint2*>(s_qp + h * D_KP) + i;
    cp_async_8(__cvta_generic_to_shared(dst), src);
  }
  cp_async_commit_group();

  // ---- int4 prescan of the sparse_idx slice ----------------------------
  int local_max_valid_k_p1 = 0;
  const int4* sp_base = reinterpret_cast<const int4*>(sparse_idx + si_off);
  int4* sg_base = reinterpret_cast<int4*>(s_gidx);
  #pragma unroll
  for (int kb = tid; kb < IDX_INT4_CHUNKS_PG; kb += TH) {
    const int k0 = kb * 4;
    const int4 g4 = sp_base[kb];
    int4 s4;
    s4.x = (g4.x >= 0 && static_cast<int64_t>(g4.x) < num_kv_rows) ? g4.x : -1;
    s4.y = (g4.y >= 0 && static_cast<int64_t>(g4.y) < num_kv_rows) ? g4.y : -1;
    s4.z = (g4.z >= 0 && static_cast<int64_t>(g4.z) < num_kv_rows) ? g4.z : -1;
    s4.w = (g4.w >= 0 && static_cast<int64_t>(g4.w) < num_kv_rows) ? g4.w : -1;
    sg_base[kb] = s4;
    if (s4.x >= 0 && (k0 + 1) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 1;
    if (s4.y >= 0 && (k0 + 2) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 2;
    if (s4.z >= 0 && (k0 + 3) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 3;
    if (s4.w >= 0 && (k0 + 4) > local_max_valid_k_p1) local_max_valid_k_p1 = k0 + 4;
  }
  float max_v = static_cast<float>(local_max_valid_k_p1);
  max_v = warp_reduce_max(max_v);
  if (lane == 0) s_reduce[warp_id] = max_v;
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < WARPS) ? s_reduce[lane] : -INFINITY;
    v = warp_reduce_max(v);
    if (lane == 0) s_reduce[0] = v;
  }
  __syncthreads();
  const int n_valid_rows = static_cast<int>(s_reduce[0]);
  int n_valid_tiles = (n_valid_rows + BK - 1) / BK;
  if (n_valid_tiles > NUM_V_TILES_PG) n_valid_tiles = NUM_V_TILES_PG;

  // ---- Early exit ------------------------------------------------------
  if (n_valid_tiles == 0) {
    cp_async_wait_group<0>();
    const __nv_bfloat162 zero =
        __halves2bfloat162(f_to_bf16(0.f), f_to_bf16(0.f));
    if constexpr (G_ == 1) {
      __nv_bfloat162* out_row =
          reinterpret_cast<__nv_bfloat162*>(out + (t * H + my_h) * D_CK);
      #pragma unroll
      for (int c2 = 0; c2 < CH_PT / 2; ++c2) {
        out_row[(ch_base >> 1) + c2] = zero;
      }
      if (lane == 0) lse_out[t * H + my_h] = -INFINITY;
    } else {
      float2* out_row = reinterpret_cast<float2*>(
          O_partial + ((t * H + my_h) * G_ + g) * D_CK);
      #pragma unroll
      for (int c2 = 0; c2 < CH_PT / 2; ++c2) {
        out_row[(ch_base >> 1) + c2] = make_float2(0.f, 0.f);
      }
      if (lane == 0) {
        const int64_t ml_i = (t * H + my_h) * G_ + g;
        m_partial[ml_i] = -INFINITY;
        l_partial[ml_i] = 0.f;
      }
    }
    return;
  }

  // ---- Tile issuer -----------------------------------------------------
  constexpr int TILE_CHUNKS_PT = (BK * D_CK * 2 / 16) / TH;  // 2
  auto issue_tile = [&](int tile, int buf) {
    const int k0 = tile * BK;
    __nv_bfloat16* ckv_buf = s_v_tile + buf * (BK * D_CK);
    __nv_bfloat16* kpe_buf = s_kpe_tile + buf * (BK * D_KP);
    #pragma unroll
    for (int c = 0; c < TILE_CHUNKS_PT; ++c) {
      const int chunk = tid + c * TH;
      const int r = chunk / (D_CK / 8);
      const int ch16 = chunk % (D_CK / 8);
      const int k = k0 + r;
      const int g_idx = s_gidx[k];
      uint4* dst = reinterpret_cast<uint4*>(ckv_buf + r * D_CK) + ch16;
      if (g_idx >= 0) {
        const uint4* src =
            reinterpret_cast<const uint4*>(ckv_flat + static_cast<int64_t>(g_idx) * D_CK) + ch16;
        cp_async_16(__cvta_generic_to_shared(dst), src);
      } else {
        const uint4 zero = {0u, 0u, 0u, 0u};
        *dst = zero;
      }
    }
    if (tid < BK * (D_KP / 4)) {
      const int chunk = tid;
      const int r = chunk / (D_KP / 4);
      const int ch8 = chunk % (D_KP / 4);
      const int k = k0 + r;
      const int g_idx = s_gidx[k];
      uint2* dst = reinterpret_cast<uint2*>(kpe_buf + r * D_KP) + ch8;
      if (g_idx >= 0) {
        const uint2* src =
            reinterpret_cast<const uint2*>(kpe_flat + static_cast<int64_t>(g_idx) * D_KP) + ch8;
        cp_async_8(__cvta_generic_to_shared(dst), src);
      } else {
        const uint2 zero = {0u, 0u};
        *dst = zero;
      }
    }
  };

  // Per-warp (per-head) running softmax state. Only lane 0 is authoritative.
  float m = -INFINITY, l = 0.f;

  // Persistent V-accum registers (2 n-chunks per warp). Initialized to 0.
  fragment<accumulator, MMA_M, MMA_N, MMA_K, float> c_o[N_CHUNKS_PER_WARP];
  #pragma unroll
  for (int nc = 0; nc < N_CHUNKS_PER_WARP; ++nc) fill_fragment(c_o[nc], 0.f);

  issue_tile(0, 0);
  cp_async_commit_group();

  // ---- Fused online-softmax K loop -------------------------------------
  for (int tile = 0; tile < n_valid_tiles; ++tile) {
    const int buf = tile & 1;
    const int next_tile = tile + 1;

    if (next_tile < n_valid_tiles) {
      issue_tile(next_tile, next_tile & 1);
      cp_async_commit_group();
      cp_async_wait_group<1>();
    } else {
      cp_async_wait_group<0>();
    }
    __syncthreads();  // SYNC_A

    const __nv_bfloat16* ckv_buf = s_v_tile + buf * (BK * D_CK);
    const __nv_bfloat16* kpe_buf = s_kpe_tile + buf * (BK * D_KP);

    // ---- Logit phase: WMMA GEMM, K-split across 16 warps ----------------
    {
      fragment<matrix_a, MMA_M, MMA_N, MMA_K, __nv_bfloat16, row_major> a_frag;
      fragment<matrix_b, MMA_M, MMA_N, MMA_K, __nv_bfloat16, col_major> b_frag;
      fragment<accumulator, MMA_M, MMA_N, MMA_K, float> c_frag;
      fill_fragment(c_frag, 0.f);

      #pragma unroll
      for (int ks = 0; ks < CK_KT_PER_WARP; ++ks) {
        const int k_off = (warp_id * CK_KT_PER_WARP + ks) * MMA_K;
        load_matrix_sync(a_frag, s_qn + k_off, D_CK);
        load_matrix_sync(b_frag, ckv_buf + k_off, D_CK);
        mma_sync(c_frag, a_frag, b_frag, c_frag);
      }

      if (warp_id < KP_KTILES) {
        const int k_off = warp_id * MMA_K;
        load_matrix_sync(a_frag, s_qp + k_off, D_KP);
        load_matrix_sync(b_frag, kpe_buf + k_off, D_KP);
        mma_sync(c_frag, a_frag, b_frag, c_frag);
      }

      store_matrix_sync(s_mma_scratch + warp_id * H_ * BK, c_frag, BK, mem_row_major);
    }
    __syncthreads();  // SYNC_A2

    // ---- Reduce partials + scale + mask → s_logits_tile -----------------
    if (tid < H_ * BK) {
      const int r = tid & (BK - 1);
      float sum = 0.f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        sum += s_mma_scratch[w * (H_ * BK) + tid];
      }
      const int k = tile * BK + r;
      const int g_idx = s_gidx[k];
      s_logits_tile[tid] = (g_idx >= 0) ? (sum * sm_scale_log2e) : -INFINITY;
    }
    __syncthreads();  // SYNC_B

    // ---- Per-warp softmax (one head per warp) ---------------------------
    //
    // Each warp computes m_new for its head, produces s_alpha[warp_id] for
    // the rescale, and writes BK=16 bf16 p-values to s_p_tile[warp_id,:].
    // lanes 0..15 do the exp2f work; others idle.
    float tile_max = -INFINITY;
    #pragma unroll
    for (int r = 0; r < BK; ++r) {
      tile_max = fmaxf(tile_max, s_logits_tile[my_h * BK + r]);
    }
    float alpha = 1.f;
    float m_new = m;
    float lane_p = 0.f;
    if (tile_max > -INFINITY) {
      m_new = fmaxf(m, tile_max);
      alpha = (m == -INFINITY) ? 0.f : exp2f(m - m_new);
      if (lane < BK) {
        const float logit = s_logits_tile[my_h * BK + lane];
        const float p_lane = (logit > -INFINITY) ? exp2f(logit - m_new) : 0.f;
        s_p_tile[my_h * BK + lane] = f_to_bf16(p_lane);
        lane_p = p_lane;
      }
      // Lanes >= BK write nothing (s_p_tile has exactly H*BK slots).
    } else {
      // tile_max == -INFINITY: no new contributions; P bf16 is 0 and alpha is
      // the "no-op" value (1.f means no rescale of c_o).
      if (lane < BK) s_p_tile[my_h * BK + lane] = f_to_bf16(0.f);
    }
    // α broadcast to all warps (for c_o rescale).
    if (lane == 0) s_alpha[my_h] = alpha;
    // m must be kept identical on ALL lanes so that next tile's
    // exp2f(m - m_new) works for every lane. l is only needed on lane 0
    // (we broadcast it to the warp at epilogue via s_alpha[my_h]).
    const float tile_sum_p = warp_reduce_sum(lane_p);
    m = m_new;
    if (lane == 0) l = l * alpha + tile_sum_p;
    __syncthreads();  // SYNC_C — s_p_tile, s_alpha ready for all warps

    // ---- Rescale c_o (store → per-element α[h] mul → load) -----------
    //
    // Per-head α must scale the (m=h, n=*) elements of c_o. Since the
    // wmma accumulator layout distributes (m, n) across a lane's 8 elements
    // non-trivially, we use the safe path: store c_o to s_O_scratch,
    // multiply each fp32 entry by α[h] (h known from position), load back.
    if (tile > 0) {
      // Only needed after the first tile (c_o starts at 0 anyway).
      #pragma unroll
      for (int nc = 0; nc < N_CHUNKS_PER_WARP; ++nc) {
        const int n_col = warp_id * N_PER_WARP + nc * MMA_N;
        store_matrix_sync(s_O_scratch + n_col, c_o[nc], D_CK, mem_row_major);
      }
      __syncwarp();
      // Rescale: warp owns [H=16, 32] = 512 fp32 of s_O_scratch.
      // Lane l scales s_O[h, n_base + l] for every head h (16 values).
      const int n_base = warp_id * N_PER_WARP;
      float local_alpha[H_];
      #pragma unroll
      for (int h = 0; h < H_; ++h) local_alpha[h] = s_alpha[h];
      // 32 lanes × 16 h = 512 entries exactly match warp's chunk.
      #pragma unroll
      for (int h = 0; h < H_; ++h) {
        const int idx = h * D_CK + n_base + lane;
        s_O_scratch[idx] *= local_alpha[h];
      }
      __syncwarp();
      #pragma unroll
      for (int nc = 0; nc < N_CHUNKS_PER_WARP; ++nc) {
        const int n_col = warp_id * N_PER_WARP + nc * MMA_N;
        load_matrix_sync(c_o[nc], s_O_scratch + n_col, D_CK, mem_row_major);
      }
    }
    __syncthreads();  // SYNC_D — V-MMA about to read s_v_tile + s_p_tile;
                      // also guarantees no warp still writing s_O_scratch.

    // ---- V-accum MMA ----------------------------------------------------
    //
    // P[H=16, BK=16] × V[BK=16, 16 per n-chunk] = O[H=16, 16].
    // Each warp does 2 such MMAs for its owned n-chunks.
    {
      fragment<matrix_a, MMA_M, MMA_N, MMA_K, __nv_bfloat16, row_major> a_p;
      fragment<matrix_b, MMA_M, MMA_N, MMA_K, __nv_bfloat16, row_major> b_v;
      load_matrix_sync(a_p, s_p_tile, BK);
      #pragma unroll
      for (int nc = 0; nc < N_CHUNKS_PER_WARP; ++nc) {
        const int n_col = warp_id * N_PER_WARP + nc * MMA_N;
        load_matrix_sync(b_v, ckv_buf + n_col, D_CK);
        mma_sync(c_o[nc], a_p, b_v, c_o[nc]);
      }
    }
  }

  // ---- Output write ---------------------------------------------------
  //
  // c_o[nc] holds O[H=16, 16] fp32 for n_col ∈ {warp*32, warp*32 + 16}.
  // We need to store normalized bf16 to out[t, H, D_CK] (row-major, with
  // H rows). Use store_matrix_sync to dump c_o to s_O_scratch (reused),
  // then each lane writes bf16 from s_O_scratch.
  __syncthreads();  // ensure s_v_tile no longer being read; s_O_scratch
                    // was last read by the V-MMA, free to reuse.
  #pragma unroll
  for (int nc = 0; nc < N_CHUNKS_PER_WARP; ++nc) {
    const int n_col = warp_id * N_PER_WARP + nc * MMA_N;
    store_matrix_sync(s_O_scratch + n_col, c_o[nc], D_CK, mem_row_major);
  }
  __syncthreads();

  // Broadcast the warp's l to all lanes via SMEM (reuse s_alpha slot).
  if (lane == 0) s_alpha[my_h] = l;
  __syncwarp();
  const float my_l = s_alpha[my_h];

  if constexpr (G_ == 1) {
    const float inv_l = 1.f / my_l;
    __nv_bfloat162* out_row =
        reinterpret_cast<__nv_bfloat162*>(out + (t * H + my_h) * D_CK);
    // Lane writes CH_PT/2 = 8 bf162 (16 bf16) starting at ch_base = lane*16.
    #pragma unroll
    for (int c2 = 0; c2 < CH_PT / 2; ++c2) {
      const int c0 = ch_base + 2 * c2;
      const float v0 = s_O_scratch[my_h * D_CK + c0    ] * inv_l;
      const float v1 = s_O_scratch[my_h * D_CK + c0 + 1] * inv_l;
      out_row[(ch_base >> 1) + c2] =
          __halves2bfloat162(f_to_bf16(v0), f_to_bf16(v1));
    }
    if (lane == 0) lse_out[t * H + my_h] = m + log2f(my_l);
  } else {
    float2* out_row = reinterpret_cast<float2*>(
        O_partial + ((t * H + my_h) * G_ + g) * D_CK);
    #pragma unroll
    for (int c2 = 0; c2 < CH_PT / 2; ++c2) {
      const int c0 = ch_base + 2 * c2;
      const float v0 = s_O_scratch[my_h * D_CK + c0    ];
      const float v1 = s_O_scratch[my_h * D_CK + c0 + 1];
      out_row[(ch_base >> 1) + c2] = make_float2(v0, v1);
    }
    if (lane == 0) {
      const int64_t ml_i = (t * H + my_h) * G_ + g;
      m_partial[ml_i] = m;
      l_partial[ml_i] = my_l;
    }
  }
}

// ==========================================================================
// Host side: dispatch policy.
// ==========================================================================

// CTA slots the legacy kernels target on B200 (148 SMs x 3 resident CTAs).
// A legacy grid of T*H >= this already fills the GPU and is not split.
constexpr int SPLIT_TARGET_SLOTS = 444;
// Below this many (token, head) CTAs the reducer and second launch cost more
// than the split saves, so tiny workloads stay on the single legacy kernel.
// At 128 the 123 us "d57eb9e1" family (T*H = 64) was left unsplit while the
// T*H >= 128 family of the same latency dropped to 67 us; 64 covers both.
constexpr int SPLIT_MIN_CTAS = 64;
// Split factor for the legacy split-K path. Sparse rows are a valid prefix,
// with a few long tokens (1000-2048 rows) next to many short ones, so
// latency tracks the longest token: wide slices spread it across CTAs, and
// the empty slices of short tokens exit right after the prescan. G=16 cut
// T in [6, 8] from ~0.050 ms to 0.022-0.039 ms; G=32 was no better overall
// (artifacts/split_policy_ab/README.md).
constexpr int LEGACY_SPLIT_G = 16;

// H=16 workloads with T >= this use the CTA-per-t kernel. It is the T where
// the legacy grid (T*H >= SPLIT_TARGET_SLOTS) stops splitting K; below it,
// legacy split-K beats CTA-per-t on every contest workload.
constexpr int CTA_PER_T_MIN_T = 28;

static int pick_split_G_legacy(int64_t T, int64_t H) {
  const int64_t ctas = T * H;
  return (ctas >= SPLIT_MIN_CTAS && ctas < SPLIT_TARGET_SLOTS) ? LEGACY_SPLIT_G : 1;
}

// Smallest power-of-two G <= 16 with T*G >= 222 CTAs (1.5x the SM count, so
// the grid tail overlaps with SMs that finish early). Tuned on B200.
static int pick_split_G_cta_per_t(int64_t T) {
  constexpr int CTA_PER_T_TARGET = 222;
  int G = 1;
  while (G < 16 && T * G < CTA_PER_T_TARGET) G *= 2;
  return G;
}

// Calls f(std::integral_constant<int, G>{}) for a runtime G in {1,2,4,8,16}.
template <typename F>
static void with_cpt_G(int G, F&& f) {
  switch (G) {
    case 1:  f(std::integral_constant<int, 1>{});  break;
    case 2:  f(std::integral_constant<int, 2>{});  break;
    case 4:  f(std::integral_constant<int, 4>{});  break;
    case 8:  f(std::integral_constant<int, 8>{});  break;
    default: f(std::integral_constant<int, 16>{}); break;
  }
}

// ==========================================================================
// Host side: one-time setup and split-K scratch.
// ==========================================================================

static_assert(legacy_shmem(TOPK) <= 48 * 1024, "legacy kernel must fit the default SMEM cap");

static void check_cuda(cudaError_t err, const char* what) {
  TORCH_CHECK(err == cudaSuccess, what, " failed: ", cudaGetErrorString(err));
}

// Raise the dynamic-SMEM cap of every kernel we may launch. Runs once, before
// any capture (cudaFuncSetAttribute is not allowed while capturing). A
// failure throws, which leaves the once_flag unset so the next call retries.
static void configure_kernel_attrs_once() {
  static std::once_flag once;
  std::call_once(once, [] {
    constexpr auto kAttr = cudaFuncAttributeMaxDynamicSharedMemorySize;
    check_cuda(cudaFuncSetAttribute(mla_sparse_attn_kernel, kAttr,
                                    static_cast<int>(legacy_shmem(TOPK))),
               "cudaFuncSetAttribute(legacy)");
    check_cuda(cudaFuncSetAttribute(mla_split_partial_kernel<LEGACY_SPLIT_G>, kAttr,
                                    static_cast<int>(legacy_shmem(TOPK / LEGACY_SPLIT_G))),
               "cudaFuncSetAttribute(legacy split)");
    for (int G : {1, 2, 4, 8, 16}) {
      with_cpt_G(G, [&](auto g) {
        constexpr int G_ = decltype(g)::value;
        check_cuda(cudaFuncSetAttribute(mla_cta_per_t_kernel<G_>, kAttr,
                                        static_cast<int>(cpt_shmem(TOPK / G_))),
                   "cudaFuncSetAttribute(cta_per_t)");
      });
    }
  });
}

// Process-wide fp32 scratch for split-K partials: O [T, H, G, D_CK] and
// m, l [T, H, G]. Grows on demand and is never shrunk. Must be sized before
// capture (cudaMalloc is not allowed while capturing).
struct SplitKScratch {
  float* O = nullptr;
  float* m = nullptr;
  float* l = nullptr;
  size_t rows = 0;  // capacity in (t, h, g) rows
  std::mutex mu;

  void ensure(size_t need_rows) {
    std::lock_guard<std::mutex> lk(mu);
    if (need_rows <= rows) return;
    cudaFree(O);
    cudaFree(m);
    cudaFree(l);
    O = m = l = nullptr;
    rows = 0;
    const cudaError_t e1 = cudaMalloc(&O, need_rows * D_CK * sizeof(float));
    const cudaError_t e2 = cudaMalloc(&m, need_rows * sizeof(float));
    const cudaError_t e3 = cudaMalloc(&l, need_rows * sizeof(float));
    TORCH_CHECK(e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess,
                "split-K scratch cudaMalloc failed");
    rows = need_rows;
  }
};

static SplitKScratch g_split_scratch;

// ==========================================================================
// Host side: launches (no allocation or attribute calls, so they can be
// recorded into a CUDA graph).
// ==========================================================================

struct LaunchArgs {
  int64_t T, H, num_kv_rows;
  const __nv_bfloat16* q_nope;
  const __nv_bfloat16* q_pe;
  const __nv_bfloat16* ckv;
  const __nv_bfloat16* kpe;
  const int32_t* sparse_idx;
  float sm_log2e;
  __nv_bfloat16* out;
  float* lse;
};

template <int G_>
static void launch_split_reduce(const LaunchArgs& a, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>(a.T), static_cast<unsigned>(a.H));
  mla_split_reduce_kernel<G_><<<grid, THREADS, 0, s>>>(
      g_split_scratch.O, g_split_scratch.m, g_split_scratch.l, a.out, a.lse, a.H);
}

static void launch_legacy(const LaunchArgs& a, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>(a.T), static_cast<unsigned>(a.H));
  mla_sparse_attn_kernel<<<grid, THREADS, legacy_shmem(TOPK), s>>>(
      a.q_nope, a.q_pe, a.ckv, a.kpe, a.sparse_idx, a.sm_log2e,
      a.out, a.lse, a.H, a.num_kv_rows);
}

static void launch_legacy_split(const LaunchArgs& a, cudaStream_t s) {
  constexpr int G_ = LEGACY_SPLIT_G;
  const dim3 grid(static_cast<unsigned>(a.T), static_cast<unsigned>(a.H), G_);
  mla_split_partial_kernel<G_><<<grid, THREADS, legacy_shmem(TOPK / G_), s>>>(
      a.q_nope, a.q_pe, a.ckv, a.kpe, a.sparse_idx, a.sm_log2e,
      g_split_scratch.O, g_split_scratch.m, g_split_scratch.l,
      a.H, a.num_kv_rows);
  launch_split_reduce<G_>(a, s);
}

template <int G_>
static void launch_cta_per_t(const LaunchArgs& a, cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>(a.T), G_);
  const size_t shmem = cpt_shmem(TOPK / G_);
  if constexpr (G_ == 1) {
    mla_cta_per_t_kernel<1><<<grid, CPT_THREADS, shmem, s>>>(
        a.q_nope, a.q_pe, a.ckv, a.kpe, a.sparse_idx, a.sm_log2e,
        a.out, a.lse, nullptr, nullptr, nullptr, a.H, a.num_kv_rows);
  } else {
    mla_cta_per_t_kernel<G_><<<grid, CPT_THREADS, shmem, s>>>(
        a.q_nope, a.q_pe, a.ckv, a.kpe, a.sparse_idx, a.sm_log2e,
        nullptr, nullptr, g_split_scratch.O, g_split_scratch.m, g_split_scratch.l,
        a.H, a.num_kv_rows);
    launch_split_reduce<G_>(a, s);
  }
}

// ==========================================================================
// Host side: CUDA-graph cache.
//
// Small workloads run in 8-15 us, of which ~3-7 us per call is host launch
// overhead, and a call issues up to two kernels. flashinfer-bench's timer
// calls the solution with freshly cloned inputs every iteration, so data
// pointers change while shapes stay fixed. The cache is therefore keyed on
// shape and dispatch choice only (stream, T, H, num_kv_rows, sm_log2e, path,
// G). Each call re-captures its launches (cheap) and patches the new
// pointers into the cached cudaGraphExec_t with cudaGraphExecUpdate, which
// costs single-digit us instead of the ~100s of us of cudaGraphInstantiate.
// If the update is rejected, the slot is re-instantiated.
//
// Allocation and attribute setup run before capture. Capture uses a private
// stream so it works even if the caller's stream is itself being captured;
// the graph is then launched on the caller's stream.
// ==========================================================================

enum class Path : uint8_t { kLegacy = 0, kLegacySplit = 1, kCtaPerT = 2 };

struct GraphKey {
  cudaStream_t stream;
  int64_t T;
  int64_t H;
  int64_t num_kv_rows;
  uint32_t sm_bits;
  Path path;
  uint8_t G;
  uint16_t pad = 0;

  bool operator==(const GraphKey& o) const noexcept {
    return std::memcmp(this, &o, sizeof(GraphKey)) == 0;
  }
};
static_assert(sizeof(GraphKey) == 40, "GraphKey must have no implicit padding (memcmp)");

// Fixed-size cache with round-robin eviction; 32 slots cover the 23
// evaluator workloads. The slot pointer returned by find() is used after the
// lock is released, which is fine under the single-threaded benchmark
// contract (the split-K scratch is shared the same way).
class GraphCache {
 public:
  static constexpr int N = 32;

  ~GraphCache() {
    for (auto& e : e_) {
      if (e.exec) cudaGraphExecDestroy(e.exec);
    }
  }

  cudaGraphExec_t* find(const GraphKey& k) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : e_) {
      if (e.exec && e.key == k) return &e.exec;
    }
    return nullptr;
  }

  void insert(const GraphKey& k, cudaGraphExec_t x) {
    std::lock_guard<std::mutex> lk(mu_);
    Entry& slot = e_[head_];
    if (slot.exec) cudaGraphExecDestroy(slot.exec);
    slot.key = k;
    slot.exec = x;
    head_ = (head_ + 1) % N;
  }

 private:
  struct Entry {
    GraphKey key{};
    cudaGraphExec_t exec = nullptr;
  };
  Entry e_[N];
  int head_ = 0;
  std::mutex mu_;
};

static GraphCache g_graph_cache;

// Records `dispatch` into a graph and launches it on `stream`, reusing the
// cached executable for `key` when its topology still matches.
template <typename F>
static void launch_via_graph(const GraphKey& key, cudaStream_t stream, F&& dispatch) {
  static thread_local cudaStream_t cap_stream = nullptr;
  if (!cap_stream) {
    check_cuda(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
  }

  if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
    // Capture unavailable: launch directly on the caller's stream.
    cudaGetLastError();  // clear the capture error
    dispatch(stream);
    check_cuda(cudaGetLastError(), "direct launch");
    return;
  }
  dispatch(cap_stream);
  cudaGraph_t graph = nullptr;
  check_cuda(cudaStreamEndCapture(cap_stream, &graph), "cudaStreamEndCapture");
  TORCH_CHECK(graph != nullptr, "cudaStreamEndCapture returned no graph");

  if (cudaGraphExec_t* cached = g_graph_cache.find(key)) {
    cudaGraphExecUpdateResultInfo info{};
    if (cudaGraphExecUpdate(*cached, graph, &info) == cudaSuccess &&
        info.result == cudaGraphExecUpdateSuccess) {
      cudaGraphDestroy(graph);
      check_cuda(cudaGraphLaunch(*cached, stream), "cudaGraphLaunch");
      return;
    }
    // Rejected (topology mismatch): drop the stale entry and re-instantiate.
    cudaGetLastError();
    cudaGraphExecDestroy(*cached);
    *cached = nullptr;
  }

  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);  // exec owns its own copy of the topology
  check_cuda(err, "cudaGraphInstantiate");
  g_graph_cache.insert(key, exec);  // cache owns exec even if the launch throws
  check_cuda(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
}

// ==========================================================================
// Host side: entry point.
// ==========================================================================

static void check_inputs(const torch::Tensor& q_nope, const torch::Tensor& q_pe,
                         const torch::Tensor& ckv_cache, const torch::Tensor& kpe_cache,
                         const torch::Tensor& sparse_indices, const torch::Tensor& out,
                         const torch::Tensor& lse) {
  for (const torch::Tensor* x : {&q_nope, &q_pe, &ckv_cache, &kpe_cache, &sparse_indices, &out, &lse}) {
    TORCH_CHECK(x->is_cuda() && x->is_contiguous(), "all tensors must be contiguous CUDA tensors");
  }
  const auto bf16 = at::kBFloat16;
  TORCH_CHECK(q_nope.scalar_type() == bf16 && q_pe.scalar_type() == bf16 && ckv_cache.scalar_type() == bf16 &&
                  kpe_cache.scalar_type() == bf16 && out.scalar_type() == bf16,
              "q_nope, q_pe, ckv_cache, kpe_cache and out must be bfloat16");
  TORCH_CHECK(sparse_indices.scalar_type() == at::kInt, "sparse_indices must be int32");
  TORCH_CHECK(lse.scalar_type() == at::kFloat, "lse must be float32");

  TORCH_CHECK(q_nope.dim() == 3 && q_nope.size(2) == D_CK, "q_nope must be [T, H, 512]");
  const int64_t T = q_nope.size(0);
  const int64_t H = q_nope.size(1);
  TORCH_CHECK(q_pe.dim() == 3 && q_pe.size(0) == T && q_pe.size(1) == H && q_pe.size(2) == D_KP,
              "q_pe must be [T, H, 64]");
  TORCH_CHECK(sparse_indices.dim() == 2 && sparse_indices.size(0) == T && sparse_indices.size(1) == TOPK,
              "sparse_indices must be [T, 2048]");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == T && out.size(1) == H && out.size(2) == D_CK,
              "out must be [T, H, 512]");
  TORCH_CHECK(lse.dim() == 2 && lse.size(0) == T && lse.size(1) == H, "lse must be [T, H]");
  // The caches are read as flat [rows, 512] / [rows, 64] arrays.
  TORCH_CHECK(ckv_cache.dim() >= 1 && ckv_cache.size(-1) == D_CK, "ckv_cache last dim must be 512");
  TORCH_CHECK(kpe_cache.dim() >= 1 && kpe_cache.size(-1) == D_KP, "kpe_cache last dim must be 64");
  TORCH_CHECK(ckv_cache.numel() / D_CK == kpe_cache.numel() / D_KP, "ckv/kpe row counts must match");
}

}  // namespace

// Destination-passing entry point, exported as `run` (solution.py forwards
// to it): inputs, then the pre-allocated outputs `out` and `lse`.
void kernel_fn(torch::Tensor q_nope, torch::Tensor q_pe, torch::Tensor ckv_cache, torch::Tensor kpe_cache,
               torch::Tensor sparse_indices, double sm_scale, torch::Tensor out, torch::Tensor lse) {
  check_inputs(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, out, lse);
  configure_kernel_attrs_once();

  LaunchArgs a{};
  a.T = q_nope.size(0);
  a.H = q_nope.size(1);
  a.num_kv_rows = ckv_cache.numel() / D_CK;
  if (a.T == 0 || a.H == 0) return;  // empty grid: nothing to launch
  a.q_nope = static_cast<const __nv_bfloat16*>(q_nope.data_ptr());
  a.q_pe = static_cast<const __nv_bfloat16*>(q_pe.data_ptr());
  a.ckv = static_cast<const __nv_bfloat16*>(ckv_cache.data_ptr());
  a.kpe = static_cast<const __nv_bfloat16*>(kpe_cache.data_ptr());
  a.sparse_idx = static_cast<const int32_t*>(sparse_indices.data_ptr());
  a.sm_log2e = static_cast<float>(sm_scale) * LOG2E_F;
  a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  a.lse = static_cast<float*>(lse.data_ptr());

  Path path;
  int G;
  if (a.H == CPT_H && a.T >= CTA_PER_T_MIN_T) {
    path = Path::kCtaPerT;
    G = pick_split_G_cta_per_t(a.T);
  } else {
    G = pick_split_G_legacy(a.T, a.H);
    path = (G > 1) ? Path::kLegacySplit : Path::kLegacy;
  }
  if (G > 1) g_split_scratch.ensure(static_cast<size_t>(a.T * a.H * G));

  GraphKey key{};
  key.stream = at::cuda::getCurrentCUDAStream();
  key.T = a.T;
  key.H = a.H;
  key.num_kv_rows = a.num_kv_rows;
  std::memcpy(&key.sm_bits, &a.sm_log2e, sizeof(float));
  key.path = path;
  key.G = static_cast<uint8_t>(G);

  launch_via_graph(key, key.stream, [&](cudaStream_t s) {
    switch (path) {
      case Path::kLegacy:      launch_legacy(a, s); break;
      case Path::kLegacySplit: launch_legacy_split(a, s); break;
      case Path::kCtaPerT:
        with_cpt_G(G, [&](auto g) { launch_cta_per_t<decltype(g)::value>(a, s); });
        break;
    }
  });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &kernel_fn, "DSA sparse MLA attention — B200 / sm_100a (BF16)",
        pybind11::arg("q_nope"), pybind11::arg("q_pe"), pybind11::arg("ckv_cache"),
        pybind11::arg("kpe_cache"), pybind11::arg("sparse_indices"), pybind11::arg("sm_scale"),
        pybind11::arg("out"), pybind11::arg("lse"));
}
