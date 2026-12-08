// Per-XCD load latency and its distribution (pointer chasing, one thread on a chosen XCD).
//
// Same random-cycle chain as pchase.hip. The kernel is launched with several blocks per XCD; only
// the first block that finds itself on the target XCD (HW_REG_XCC_ID) runs the chase. Each of
// NSAMP timed loads is bracketed by s_memtime (shader clock), and the per-load cycle counts are
// kept in LDS (storing to global memory would add to vmcnt, which the load waits on) and copied
// out at the end. The s_memtime overhead is included; compare with pchase.hip's mean to remove it.
//
// Output (CSV on stdout): xcd,footprint_bytes,sample,cycles
// Usage: pchase_xcd
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x)                                                                                    \
  do {                                                                                              \
    hipError_t e = (x);                                                                             \
    if (e != hipSuccess) {                                                                          \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e));              \
      exit(1);                                                                                      \
    }                                                                                               \
  } while (0)

constexpr size_t LINE = 128;
constexpr size_t STRIDE = LINE / sizeof(uint32_t);
constexpr uint32_t WARM_STEPS = 1u << 16;
constexpr int NSAMP = 4096;
constexpr int BLOCKS_PER_XCD = 8;

__device__ __forceinline__ uint32_t load_vmem(const uint32_t* p) {
  uint32_t v;
  asm volatile("global_load_dword %0, %1, off\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t memtime() {
  uint64_t t;
  asm volatile("s_memtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t) : : "memory");
  return t;
}

__device__ __forceinline__ uint32_t xcc_id() {
  uint32_t x;
  asm volatile("s_getreg_b32 %0, hwreg(20, 0, 4)" : "=s"(x));
  return x;
}

__global__ void touch(const uint32_t* buf, size_t lines, uint32_t* sink) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < lines; i += (size_t)gridDim.x * blockDim.x)
    acc += load_vmem(buf + i * STRIDE);
  if (acc == 0xFFFFFFFFu) *sink = acc;
}

__global__ void chase_on_xcd(const uint32_t* buf, uint32_t warm, uint32_t target, int* claim,
                             uint32_t* samples, uint32_t* info) {
  __shared__ uint32_t lat[NSAMP];
  if (threadIdx.x != 0) return;
  uint32_t x = xcc_id();
  if (x != target || atomicCAS(claim, 0, 1) != 0) return;
  uint32_t idx = 0;
  for (uint32_t i = 0; i < warm; ++i) idx = load_vmem(buf + idx);
  for (int i = 0; i < NSAMP; ++i) {
    uint64_t t0 = memtime();
    idx = load_vmem(buf + idx);
    uint64_t t1 = memtime();
    lat[i] = (uint32_t)(t1 - t0);
  }
  for (int i = 0; i < NSAMP; ++i) samples[i] = lat[i];
  info[0] = x;
  info[1] = idx;
}

int main() {
  hipDeviceProp_t prop;
  CHECK(hipGetDeviceProperties(&prop, 0));
  // XCD count from the KFD topology is what hwinfo.py uses; here the XCC id field is 4 bits, and
  // unused targets simply never claim. Try 0..15 and report the ones that ran.
  const std::vector<size_t> sizes = {1u << 20, 32u << 20, (size_t)2 << 30};  // L2, MALL, HBM
  uint32_t *buf, *samples, *info, *sink;
  int* claim;
  CHECK(hipMalloc(&buf, sizes.back()));
  CHECK(hipMalloc(&samples, NSAMP * sizeof(uint32_t)));
  CHECK(hipMalloc(&info, 2 * sizeof(uint32_t)));
  CHECK(hipMalloc(&sink, sizeof(uint32_t)));
  CHECK(hipMalloc(&claim, sizeof(int)));
  std::mt19937_64 rng(12345);
  std::vector<uint32_t> host_samples(NSAMP);

  printf("xcd,footprint_bytes,sample,cycles\n");
  for (size_t bytes : sizes) {
    size_t lines = bytes / LINE;
    std::vector<uint32_t> perm(lines);
    for (size_t i = 0; i < lines; ++i) perm[i] = (uint32_t)i;
    for (size_t i = lines - 1; i > 0; --i) std::swap(perm[i], perm[std::uniform_int_distribution<size_t>(0, i - 1)(rng)]);
    std::vector<uint32_t> host(bytes / sizeof(uint32_t), 0);
    for (size_t i = 0; i < lines; ++i) host[i * STRIDE] = perm[i] * (uint32_t)STRIDE;
    CHECK(hipMemcpy(buf, host.data(), bytes, hipMemcpyHostToDevice));
    int ran = 0;
    for (uint32_t target = 0; target < 16; ++target) {
      CHECK(hipMemset(claim, 0, sizeof(int)));
      CHECK(hipMemset(info, 0xFF, 2 * sizeof(uint32_t)));
      hipLaunchKernelGGL(touch, dim3(1024), dim3(256), 0, 0, buf, lines, sink);
      uint32_t warm = (uint32_t)std::min<size_t>(lines, WARM_STEPS);
      hipLaunchKernelGGL(chase_on_xcd, dim3(16 * BLOCKS_PER_XCD), dim3(64), 0, 0, buf, warm, target, claim,
                         samples, info);
      CHECK(hipDeviceSynchronize());
      uint32_t inf[2];
      CHECK(hipMemcpy(inf, info, sizeof(inf), hipMemcpyDeviceToHost));
      if (inf[0] != target) continue;  // no block landed on this XCD (it does not exist)
      ++ran;
      CHECK(hipMemcpy(host_samples.data(), samples, NSAMP * sizeof(uint32_t), hipMemcpyDeviceToHost));
      for (int i = 0; i < NSAMP; ++i) printf("%u,%zu,%d,%u\n", target, bytes, i, host_samples[i]);
    }
    fprintf(stderr, "footprint %zu: %d XCDs measured\n", bytes, ran);
  }
  return 0;
}
