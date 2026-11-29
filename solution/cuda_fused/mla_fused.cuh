// Single-launch DSA sparse MLA for H=16, D=512+64, TOPK=2048 (sm_100a / B200).
//
// CUDA version of the fused Triton kernel (`readable` branch,
// solution/triton/kernel.py::_fused), built around thread-block clusters.
// One launch, grid (G, T): the G CTAs of a token are one cluster. Each token
// takes one of two paths, chosen from its own index row (every CTA of the
// token reads the same row, so they agree):
//
//   direct (last valid position < DIRECT_MAX): every CTA scores all of the
//     token's keys and accumulates only its own output columns
//     [slot*W, slot*W+W), W = 512/G. Nothing is exchanged.
//
//   split: CTA `slot` owns index positions slot, slot+G, slot+2G, ... and
//     folds them into an online softmax over all 16 heads and the whole
//     512-wide value. Column block dst of that partial (bf16, unnormalized)
//     and the per-head (m, l) are pushed into CTA dst's shared memory with
//     st.shared::cluster; after one cluster barrier every CTA merges its
//     column block locally.
//
// Against the Triton kernel the cluster removes the fp32 partial round trip
// through L2 and the global spin counter, and cannot deadlock (a cluster is
// co-scheduled, so any T is correct; extra clusters just queue).
//
// Per CTA: a cp.async ring of STAGES tiles of BK index slots. Per tile the
// 576-wide score is split 4 ways over warps (partials summed in the softmax),
// then online softmax (base 2) and P.V, with mma.sync m16n8k16 bf16 and
// ldmatrix issued ahead of the mma that consumes it.
//
// Measured on B200 (artifacts/cuda_fused/README.md):
//   * Divergent select chains cost ~2 us: the quad transpose that prepares
//     the 16 B remote stores is branch-free (shfl_xor + select).
//   * fp32 atomicAdd on shared memory is a CAS spin loop on sm_100a, so the
//     k-split score partials are plain stores.
//   * ldmatrix -> mma latency (~96 + 21 cycles) dominated each tile until the
//     loops were fully unrolled with loads issued ahead.
//   * Pulling partials over DSMEM, fp32 / 8 B remote stores and TMA bulk
//     gathers were all slower than what is here.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mla_fused {

constexpr int H = 16;
constexpr int D = 512;
constexpr int DP = 64;
constexpr int DK = D + DP;       // 576 bf16 per key / query row
constexpr int TOPK = 2048;
constexpr int THREADS = 256;
constexpr int NWARPS = THREADS / 32;
constexpr int ROW = DK + 8;      // padded smem row: 1168 B (16 B mod 128, ldmatrix conflict-free)
constexpr int CHUNKS = DK / 8;   // 72 x 16 B per row
constexpr int KSTEPS = DK / 16;  // 36 k16 steps per dot product
constexpr int SKS = 4;           // score k-splits over warps
constexpr int SKPW = KSTEPS / SKS;  // 9 k16 steps per warp
constexpr int SNG = NWARPS / SKS;   // 2 n-tile groups
static_assert(KSTEPS % SKS == 0 && SKPW % 3 == 0, "score split");

// Compile-time configuration.
//   BK         keys per tile           STAGES     tiles in flight
//   MIN_BLOCKS CTAs per SM (launch bounds)
//   RECV_IN_Q  the receive buffer aliases Q (saves ~18 KB of smem); peers may
//              then only push after every CTA's last scoring step, so the
//              cluster arrive moves there.
template <int BK_, int STAGES_, int MIN_BLOCKS_, bool RECV_IN_Q_, int DIRECT_MAX_ = 32>
struct Cfg {
  static constexpr int BK = BK_;
  static constexpr int STAGES = STAGES_;
  static constexpr int MIN_BLOCKS = MIN_BLOCKS_;
  static constexpr bool RECV_IN_Q = RECV_IN_Q_;
  static constexpr int DIRECT_MAX = DIRECT_MAX_;  // direct path below this many positions
  static constexpr int S_ROW = BK + 4;            // fp32 score partial row
  static constexpr int P_ROW = BK + 8;            // bf16 probability row
  static constexpr int SNTW = BK / 8 / SNG;       // score n-tiles per warp
  static_assert(BK % 16 == 0 && SNTW >= 1, "tile is whole k16 steps");
  static_assert(DIRECT_MAX <= STAGES * BK, "direct path fits one ring");
};

// 32-key tiles x3, 1 CTA/SM: best while every token's 16-CTA cluster is
// co-resident (T <= 7 on B200).
using CfgWide = Cfg<32, 3, 1, false>;
// 32-key tiles x2, 2 CTAs/SM, receive buffer in Q: 14 co-resident clusters.
using CfgDense = Cfg<32, 2, 2, true>;

template <class C, int G>
struct Smem {
  static constexpr int SLOTS = TOPK / G;
  static constexpr int W = D / G;
  // Receive block per source CTA: acc[16][W] bf16 (unnormalized), m[16], l[16].
  static constexpr size_t blk_acc = size_t(H) * W * 2;
  static constexpr size_t blk = blk_acc + 2 * H * 4;
  static constexpr size_t q_bytes = size_t(H) * ROW * 2;
  static constexpr size_t recv_bytes = size_t(G) * blk;
  static constexpr size_t ring_bytes = size_t(C::STAGES) * C::BK * ROW * 2;
  static constexpr size_t q = 0;
  static constexpr size_t k = C::RECV_IN_Q
      ? ((q_bytes > recv_bytes ? q_bytes : recv_bytes) + 127) / 128 * 128
      : q_bytes;
  static constexpr size_t recv = C::RECV_IN_Q ? 0 : k + ring_bytes;
  static constexpr size_t s = C::RECV_IN_Q ? k + ring_bytes : recv + recv_bytes;
  static constexpr size_t p = s + size_t(SKS) * H * C::S_ROW * 4;   // score partials
  static constexpr size_t idx = p + size_t(H) * C::P_ROW * 2;       // split: own slots
  static constexpr size_t idxd = idx + size_t(SLOTS) * 4;           // direct: positions 0..
  static constexpr size_t alpha = idxd + size_t(C::DIRECT_MAX) * 4;
  static constexpr size_t lfin = alpha + H * 4;
  static constexpr size_t wmax = lfin + H * 4;
  static constexpr size_t total = wmax + 2 * NWARPS * 4;
  static_assert(blk % 16 == 0 && recv % 16 == 0, "16 B remote stores");
};

// ---- PTX helpers -----------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
// Not volatile: pure register op, so ptxas may schedule it freely.
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_v4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared::cluster.v4.b32 [%0], {%1,%2,%3,%4};\n"
               ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void st_cluster_f32(uint32_t addr, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;\n" ::"r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

// ---- kernel ----------------------------------------------------------------

// Grid (G, T), cluster (G, 1, 1): blockIdx.x is the cluster rank.
template <class C, int G>
__global__ void __launch_bounds__(THREADS, C::MIN_BLOCKS) fused_kernel(
    const __nv_bfloat16* __restrict__ q_nope,  // [T,16,512]
    const __nv_bfloat16* __restrict__ q_pe,    // [T,16,64]
    const __nv_bfloat16* __restrict__ ckv,     // [n_kv,512]
    const __nv_bfloat16* __restrict__ kpe,     // [n_kv,64]
    const int32_t* __restrict__ indices,       // [T,2048], -1 = padding
    float sm_log2e,
    __nv_bfloat16* __restrict__ out,           // [T,16,512]
    float* __restrict__ lse,                   // [T,16], base 2
    int64_t n_kv) {
  using L = Smem<C, G>;
  constexpr int BK = C::BK, STAGES = C::STAGES, S_ROW = C::S_ROW, P_ROW = C::P_ROW;
  constexpr int SNTW = C::SNTW;
  constexpr int W = L::W;  // output columns this CTA writes

  // Peers must be running before we touch their shared memory; this arrive
  // pairs with the wait before the first remote store (RECV_IN_Q arrives
  // later, once sQ is no longer read).
  if constexpr (!C::RECV_IN_Q) cluster_arrive_relaxed();

  extern __shared__ __align__(128) uint8_t smem[];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem + L::q);
  __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem + L::k);
  uint8_t* recv = smem + L::recv;
  float* sS = reinterpret_cast<float*>(smem + L::s);
  __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(smem + L::p);
  int* sIdx = reinterpret_cast<int*>(smem + L::idx);
  int* sIdxD = reinterpret_cast<int*>(smem + L::idxd);
  float* sAlpha = reinterpret_cast<float*>(smem + L::alpha);
  float* sLfin = reinterpret_cast<float*>(smem + L::lfin);
  int* sWmax = reinterpret_cast<int*>(smem + L::wmax);

  const int slot = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2, q4 = lane & 3;  // mma fragment row / column pair

  // 1. Index row first (its latency gates the gather), then Q via cp.async.
  const int4* row4 = reinterpret_cast<const int4*>(indices + int64_t(t) * TOPK);
  int4 iv[2];
  iv[0] = __ldg(row4 + tid);
  iv[1] = __ldg(row4 + tid + THREADS);
  {
    const __nv_bfloat16* qn = q_nope + int64_t(t) * H * D;
    const __nv_bfloat16* qp = q_pe + int64_t(t) * H * DP;
    for (int c = tid; c < H * CHUNKS; c += THREADS) {
      const int h = c / CHUNKS, ch = c - h * CHUNKS;
      const void* src = ch < D / 8 ? (const void*)(qn + h * D + ch * 8)
                                   : (const void*)(qp + h * DP + (ch - D / 8) * 8);
      cp16(smem_u32(sQ + h * ROW + ch * 8), src, 16);
    }
    cp_commit();
  }

  // 2. Scan the row: this CTA's slots (split), the first DIRECT_MAX positions
  // (direct), and `last`, the token's last valid position.
  int mycount = 0, last = -1;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int base = 4 * (tid + half * THREADS);
    const int e[4] = {iv[half].x, iv[half].y, iv[half].z, iv[half].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int p = base + i;
      const bool ok = e[i] >= 0 && int64_t(e[i]) < n_kv;
      const int v = ok ? e[i] : -1;
      if (ok) last = p;
      if (p % G == slot) {
        sIdx[p / G] = v;
        if (ok) mycount = p / G + 1;
      }
      if (p < C::DIRECT_MAX) sIdxD[p] = v;
    }
  }
  mycount = __reduce_max_sync(0xffffffffu, mycount);
  last = __reduce_max_sync(0xffffffffu, last);
  if (lane == 0) {
    sWmax[warp] = mycount;
    sWmax[NWARPS + warp] = last;
  }
  __syncthreads();
  int count = 0;
  last = -1;
#pragma unroll
  for (int w = 0; w < NWARPS; ++w) {
    count = max(count, sWmax[w]);
    last = max(last, sWmax[NWARPS + w]);
  }
  const bool direct = last < C::DIRECT_MAX;
  if (C::RECV_IN_Q && direct) cluster_arrive_relaxed();  // direct never pushes
  const int* tidx = direct ? sIdxD : sIdx;
  if (direct) count = last + 1;

  // Softmax threads: row tid/16, 16 threads per row.
  const int srow = tid >> 4, ssub = tid & 15;
  float m_run = -INFINITY, l_run = 0.f;
  // PV: split -> warp owns columns [64*warp, +64) (8 n-tiles); direct ->
  // warp w < W/8 owns columns [slot*W + 8w, +8) (1 n-tile).
  const int pv_col0 = direct ? slot * W + warp * 8 : warp * 64;
  const int pv_nt = direct ? (warp < W / 8 ? 1 : 0) : 8;
  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

  // 3. Gather ring: tile i goes to buffer i % STAGES via 16 B cp.async;
  // invalid / tail rows are zero-filled. One commit group per tile (empty
  // past the end) after Q's group, so the wait counts are constants.
  const int ntiles = (count + BK - 1) / BK;
  auto issue = [&](int tl) {
    if (tl < ntiles) {
      const int base = tl * BK, nk = min(BK, count - base);
      __nv_bfloat16* buf = sK + (tl % STAGES) * BK * ROW;
      for (int c = tid; c < BK * CHUNKS; c += THREADS) {
        const int r = c / CHUNKS, ch = c - r * CHUNKS;
        const int gi = r < nk ? tidx[base + r] : -1;
        const bool ok = gi >= 0;
        const int64_t row = ok ? gi : 0;
        const void* src = ch < D / 8 ? (const void*)(ckv + row * D + ch * 8)
                                     : (const void*)(kpe + row * DP + (ch - D / 8) * 8);
        cp16(smem_u32(buf + r * ROW + ch * 8), src, ok ? 16 : 0);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int i = 0; i < STAGES; ++i) issue(i);

  for (int tl = 0; tl < ntiles; ++tl) {
    const int tile0 = tl * BK;
    const int nk = min(BK, count - tile0);
    const __nv_bfloat16* sKt = sK + (tl % STAGES) * BK * ROW;
    if (tl == 0) cp_wait_group<STAGES - 1>(); else cp_wait_group<STAGES - 2>();
    __syncthreads();
    if (tl >= 1) issue(tl + STAGES - 1);  // into the buffer tile tl-1 just freed

    // 4. Scores S[16][BK] = Q . K^T over the whole tile (tail rows are masked
    // in the softmax). Warp (ks, ng): k-steps [ks*SKPW, +SKPW), n-tiles ng,
    // ng+SNG, ...; ldmatrix runs three k-steps ahead of the mma.
    {
      const int ks = warp % SKS, ng = warp / SKS;
      const uint32_t a_base = smem_u32(sQ + (lane & 15) * ROW + (lane >> 4) * 8) + ks * SKPW * 32;
      uint32_t b_base[SNTW];
#pragma unroll
      for (int j = 0; j < SNTW; ++j)
        b_base[j] = smem_u32(sKt + ((ng + SNG * j) * 8 + (lane & 7)) * ROW + ((lane >> 3) & 1) * 8) +
                    ks * SKPW * 32;
      float c[SNTW][4];
#pragma unroll
      for (int j = 0; j < SNTW; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
#pragma unroll
      for (int k0 = 0; k0 < SKPW; k0 += 3) {
        uint32_t a[3][4], b[3][SNTW][2];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
          ldsm_x4(a_base + (k0 + i) * 32, a[i][0], a[i][1], a[i][2], a[i][3]);
#pragma unroll
          for (int j = 0; j < SNTW; ++j) ldsm_x2(b_base[j] + (k0 + i) * 32, b[i][j][0], b[i][j][1]);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i)
#pragma unroll
          for (int j = 0; j < SNTW; ++j)
            mma16816(c[j], a[i][0], a[i][1], a[i][2], a[i][3], b[i][j][0], b[i][j][1]);
      }
      float* part = sS + ks * H * S_ROW;  // plain stores; the softmax sums the SKS partials
#pragma unroll
      for (int j = 0; j < SNTW; ++j) {
        const int col = (ng + SNG * j) * 8 + 2 * q4;
        *reinterpret_cast<float2*>(part + g * S_ROW + col) = make_float2(c[j][0], c[j][1]);
        *reinterpret_cast<float2*>(part + (g + 8) * S_ROW + col) = make_float2(c[j][2], c[j][3]);
      }
    }
    __syncthreads();
    // Our last read of sQ is done: peers may overwrite it with partials.
    if (C::RECV_IN_Q && !direct && tl == ntiles - 1) cluster_arrive_release();

    // 5. Online softmax, base 2.
    {
      float s[BK / 16];
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < BK / 16; ++i) {
        const int j = ssub + 16 * i;
        const bool ok = j < nk && tidx[tile0 + j] >= 0;
        float sum_k = 0.f;
#pragma unroll
        for (int k = 0; k < SKS; ++k) sum_k += sS[(k * H + srow) * S_ROW + j];
        s[i] = ok ? sum_k * sm_log2e : -INFINITY;
        mx = fmaxf(mx, s[i]);
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_new = fmaxf(m_run, mx);
      const float m_ref = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = exp2f(m_run - m_ref);
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < BK / 16; ++i) {
        const float pr = exp2f(s[i] - m_ref);
        sum += pr;
        sP[srow * P_ROW + ssub + 16 * i] = __float2bfloat16_rn(pr);
      }
      l_run = l_run * alpha + sum;
      m_run = m_new;
      if (ssub == 0) sAlpha[srow] = alpha;
    }
    __syncthreads();

    // 6. acc = acc * alpha + P . V over this warp's columns.
    if (pv_nt > 0) {
      const float al0 = sAlpha[g], al1 = sAlpha[g + 8];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        acc[n][0] *= al0; acc[n][1] *= al0;
        acc[n][2] *= al1; acc[n][3] *= al1;
      }
      const uint32_t p_base = smem_u32(sP + (lane & 15) * P_ROW + (lane >> 4) * 8);
      if (pv_nt == 8) {
        const uint32_t v_base = smem_u32(
            sKt + ((lane & 7) + ((lane >> 3) & 1) * 8) * ROW + pv_col0 + (lane >> 4) * 8);
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt) {
          uint32_t a0, a1, a2, a3, b[4][4];
          ldsm_x4(p_base + kt * 32, a0, a1, a2, a3);
#pragma unroll
          for (int np = 0; np < 4; ++np)
            ldsm_x4_t(v_base + (kt * 16 * ROW + np * 16) * 2, b[np][0], b[np][1], b[np][2], b[np][3]);
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma16816(acc[2 * np], a0, a1, a2, a3, b[np][0], b[np][1]);
            mma16816(acc[2 * np + 1], a0, a1, a2, a3, b[np][2], b[np][3]);
          }
        }
      } else {
        const uint32_t v_base = smem_u32(sKt + ((lane & 7) + ((lane >> 3) & 1) * 8) * ROW + pv_col0);
        uint32_t a[BK / 16][4], b[BK / 16][2];
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt) {
          ldsm_x4(p_base + kt * 32, a[kt][0], a[kt][1], a[kt][2], a[kt][3]);
          ldsm_x2_t(v_base + kt * 16 * ROW * 2, b[kt][0], b[kt][1]);
        }
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt)
          mma16816(acc[0], a[kt][0], a[kt][1], a[kt][2], a[kt][3], b[kt][0], b[kt][1]);
      }
    }
  }
  if (C::RECV_IN_Q && !direct && ntiles == 0) cluster_arrive_relaxed();

#pragma unroll
  for (int o = 8; o; o >>= 1) l_run += __shfl_xor_sync(0xffffffffu, l_run, o);

  if (direct) {
    // 7d. Normalize and write this CTA's columns; nothing to exchange.
    if (ssub == 0) sLfin[srow] = l_run;
    __syncthreads();
    if (pv_nt > 0) {
      const float l0 = sLfin[g], l1 = sLfin[g + 8];
      const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
      const int col = pv_col0 + 2 * q4;
      *reinterpret_cast<__nv_bfloat162*>(out + (int64_t(t) * H + g) * D + col) =
          __floats2bfloat162_rn(acc[0][0] * i0, acc[0][1] * i0);
      *reinterpret_cast<__nv_bfloat162*>(out + (int64_t(t) * H + g + 8) * D + col) =
          __floats2bfloat162_rn(acc[0][2] * i1, acc[0][3] * i1);
    }
    if (slot == 0 && ssub == 0)
      lse[int64_t(t) * H + srow] = l_run > 0.f ? m_run + log2f(l_run) : -INFINITY;
    cluster_wait();  // pairs this CTA's arrive
    return;
  }

  // 7s. Pack acc to bf16 and transpose each quad (4x4 of u32, branch-free) so
  // lane q4 owns one whole 8-column piece: row g + (q4&1)*8, n-tile
  // 2*np + (q4>>1). With M[lane][e] = x[e], lane q ends with column q.
  uint32_t piece[4][4];
  {
    const bool b0 = q4 & 1, b1 = q4 & 2;
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const uint32_t x0 = pack_bf16(acc[2 * np][0], acc[2 * np][1]);
      const uint32_t x1 = pack_bf16(acc[2 * np][2], acc[2 * np][3]);
      const uint32_t x2 = pack_bf16(acc[2 * np + 1][0], acc[2 * np + 1][1]);
      const uint32_t x3 = pack_bf16(acc[2 * np + 1][2], acc[2 * np + 1][3]);
      // Stage 1 (xor 2): keep the columns with bit1 == b1, send the others.
      const uint32_t k0 = b1 ? x2 : x0, k1 = b1 ? x3 : x1;
      const uint32_t p0 = __shfl_xor_sync(0xffffffffu, b1 ? x0 : x2, 2);
      const uint32_t p1 = __shfl_xor_sync(0xffffffffu, b1 ? x1 : x3, 2);
      // Stage 2 (xor 1): keep column q, send column q^1.
      const uint32_t own = b0 ? k1 : k0, own2 = b0 ? p1 : p0;
      const uint32_t r1 = __shfl_xor_sync(0xffffffffu, b0 ? k0 : k1, 1);  // row q^1
      const uint32_t r3 = __shfl_xor_sync(0xffffffffu, b0 ? p0 : p1, 1);  // row q^3
      // Row r holds vals[r ^ q], vals = {own, r1, own2, r3}.
      const uint32_t a0 = b0 ? r1 : own, a1 = b0 ? own : r1;
      const uint32_t c0 = b0 ? r3 : own2, c1 = b0 ? own2 : r3;
      piece[np][0] = b1 ? c0 : a0;
      piece[np][1] = b1 ? c1 : a1;
      piece[np][2] = b1 ? a0 : c0;
      piece[np][3] = b1 ? a1 : c1;
    }
  }
  const int prow = g + (q4 & 1) * 8;
  const uint32_t my_blk = smem_u32(recv + slot * L::blk);

  cluster_wait();  // every peer has started (and, with RECV_IN_Q, is done with sQ)
  // (m, l) of row srow to every destination: 16 threads per row, one per dst.
  if (ssub < G) {
    st_cluster_f32(mapa(my_blk + uint32_t(L::blk_acc) + srow * 4, ssub), m_run);
    st_cluster_f32(mapa(my_blk + uint32_t(L::blk_acc) + (H + srow) * 4, ssub), l_run);
  }
  if (count > 0) {
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int col = warp * 64 + (2 * np + (q4 >> 1)) * 8;
      const int dst = col / W;
      st_cluster_v4(mapa(my_blk + uint32_t((prow * W + (col - dst * W)) * 2), dst),
                    piece[np][0], piece[np][1], piece[np][2], piece[np][3]);
    }
  }
  cluster_arrive_release();  // all partials have landed in their owners' smem
  cluster_wait();

  // 8. Merge columns [slot*W, slot*W+W) locally. Branch-free: an empty peer
  // (m = -inf) never wrote its acc, so its value is selected away.
  constexpr int PAIRS = W / 2;
  for (int i = tid; i < H * PAIRS; i += THREADS) {
    const int r = i / PAIRS, lc = 2 * (i - r * PAIRS);
    float ms[G];
    float mt = -INFINITY;
#pragma unroll
    for (int s = 0; s < G; ++s) {
      ms[s] = reinterpret_cast<const float*>(recv + s * L::blk + L::blk_acc)[r];
      mt = fmaxf(mt, ms[s]);
    }
    const float mref = mt == -INFINITY ? 0.f : mt;
    float lsum = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (int s = 0; s < G; ++s) {
      const bool live = ms[s] != -INFINITY;
      const float wgt = exp2f(ms[s] - mref);
      const float ls = reinterpret_cast<const float*>(recv + s * L::blk + L::blk_acc)[H + r];
      const float2 v = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162*>(recv + s * L::blk + (r * W + lc) * 2));
      lsum += live ? ls * wgt : 0.f;
      o0 += live ? v.x * wgt : 0.f;
      o1 += live ? v.y * wgt : 0.f;
    }
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const int col = slot * W + lc;
    *reinterpret_cast<__nv_bfloat162*>(out + (int64_t(t) * H + r) * D + col) =
        __floats2bfloat162_rn(o0 * inv, o1 * inv);
    if (slot == 0 && lc == 0)
      lse[int64_t(t) * H + r] = lsum > 0.f ? mt + log2f(lsum) : -INFINITY;
  }
}

// ---- host ------------------------------------------------------------------

template <class C, int G>
inline cudaError_t configure() {
  static const cudaError_t status = [] {
    cudaError_t e = cudaFuncSetAttribute(fused_kernel<C, G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         int(Smem<C, G>::total));
    if (e == cudaSuccess && G > 8)
      e = cudaFuncSetAttribute(fused_kernel<C, G>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    return e;
  }();
  return status;
}

template <class C, int G>
inline cudaLaunchConfig_t launch_config(int T, cudaStream_t stream, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G, T, 1);
  cfg.blockDim = dim3(THREADS, 1, 1);
  cfg.dynamicSmemBytes = Smem<C, G>::total;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = G;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

template <class C, int G>
inline cudaError_t launch(int T, const __nv_bfloat16* qn, const __nv_bfloat16* qp,
                          const __nv_bfloat16* ckv, const __nv_bfloat16* kpe, const int32_t* idx,
                          float sm_log2e, __nv_bfloat16* out, float* lse, int64_t n_kv,
                          cudaStream_t stream) {
  const cudaError_t err = configure<C, G>();
  if (err != cudaSuccess) return err;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = launch_config<C, G>(T, stream, attr);
  return cudaLaunchKernelEx(&cfg, fused_kernel<C, G>, qn, qp, ckv, kpe, idx, sm_log2e, out, lse, n_kv);
}

// How many G-clusters can be resident at once (0 if this config cannot launch).
template <class C, int G>
inline int max_active_clusters() {
  if (configure<C, G>() != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = launch_config<C, G>(1, nullptr, attr);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, fused_kernel<C, G>, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n;
}

}  // namespace mla_fused
