"""Microbenchmark mma.sync / ldmatrix / bar.sync latency on B200 (clock64)."""
import modal

app = modal.App("dsa-mma-bench")
image = modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:latest").env({"CUDA_HOME": "/usr/local/cuda"})

SRC = r'''
#include <cstdio>
#include <cstdint>
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int CH>
__global__ void k_mma(long long* out, int n, uint32_t seed) {
  float c[CH][4] = {};
  uint32_t a = seed * threadIdx.x;
  __syncwarp();
  long long t0 = clock64();
  for (int i = 0; i < n; ++i) {
#pragma unroll
    for (int j = 0; j < CH; ++j) mma(c[j], a, a + 1, a + 2, a + 3, a + j, a ^ j);
  }
  float s = 0; for (int j = 0; j < CH; ++j) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
  long long t1 = clock64();
  if (threadIdx.x % 32 == 0) out[blockIdx.x * 32 + threadIdx.x / 32] = (t1 - t0);
  if (s == 1234.5f) out[0] = 0;
}
__global__ void k_ldsm(long long* out, int n) {
  __shared__ __align__(16) uint16_t buf[16 * 1024];
  for (int i = threadIdx.x; i < 16 * 1024; i += blockDim.x) buf[i] = 0;
  __syncthreads();
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(buf + (threadIdx.x % 16) * 64);
  uint32_t r0 = 0, r1, r2, r3;
  long long t0 = clock64();
  for (int i = 0; i < n; ++i) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr + (r0 & 1)));
  }
  long long t1 = clock64();
  if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
  if (r1 == 77) out[1] = r2 + r3;
}
__global__ void k_bar(long long* out, int n) {
  long long t0 = clock64();
  for (int i = 0; i < n; ++i) __syncthreads();
  long long t1 = clock64();
  if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
}
int main() {
  long long* d; cudaMalloc(&d, 1 << 20);
  long long h[256];
  const int n = 1000;
  auto run = [&](const char* name, void (*f)(long long*, int, uint32_t), int warps, int perwarp) {
    f<<<1, warps * 32>>>(d, n, 3); cudaDeviceSynchronize();
    f<<<1, warps * 32>>>(d, n, 3); cudaDeviceSynchronize();
    cudaMemcpy(h, d, 8 * warps, cudaMemcpyDeviceToHost);
    long long mx = 0; for (int i = 0; i < warps; ++i) mx = h[i] > mx ? h[i] : mx;
    printf("%-28s warps=%2d : %.2f cycles per mma per warp, SM rate %.2f mma/cycle\n", name, warps,
           (double)mx / (n * perwarp), (double)warps * n * perwarp / mx);
  };
  run("mma chain=1 (latency)", k_mma<1>, 1, 1);
  run("mma chains=4", k_mma<4>, 1, 4);
  run("mma chains=8", k_mma<8>, 1, 8);
  run("mma chains=8", k_mma<8>, 4, 8);
  run("mma chains=8", k_mma<8>, 8, 8);
  run("mma chains=8", k_mma<8>, 16, 8);
  k_ldsm<<<1, 32>>>(d, n); cudaDeviceSynchronize(); k_ldsm<<<1, 32>>>(d, n); cudaDeviceSynchronize();
  cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost);
  printf("ldmatrix.x4 dependent latency: %.1f cycles\n", (double)h[0] / n);
  k_bar<<<1, 256>>>(d, n); cudaDeviceSynchronize(); k_bar<<<1, 256>>>(d, n); cudaDeviceSynchronize();
  cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost);
  printf("__syncthreads (256 thr): %.1f cycles\n", (double)h[0] / n);
  int clk; cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  printf("clock rate attr: %d kHz\n", clk);
  return 0;
}
'''


@app.function(image=image, gpu="B200:1", timeout=600)
def bench() -> str:
    import subprocess
    open("/tmp/b.cu", "w").write(SRC)
    r = subprocess.run(["bash", "-lc", "cd /tmp && nvcc -O3 -gencode arch=compute_100a,code=sm_100a b.cu -o b && ./b"],
                       capture_output=True, text=True)
    return r.stdout + r.stderr


@app.local_entrypoint()
def main():
    print(bench.remote())
