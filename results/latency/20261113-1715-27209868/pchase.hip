// Pointer-chasing load latency per memory level on one GPU (MI300 family).
//
// One thread follows a random cyclic chain of 128-byte lines (Sattolo permutation, so there is no
// stride for a prefetcher to learn) through a buffer of a given footprint. Every load depends on the
// previous one, so time / steps = load-to-use latency. Sweeping the footprint shows one plateau per
// level: vL1D (per CU), L2 (per XCD), MALL / Infinity Cache (shared), HBM.
//
// The load is written as inline asm `global_load_dword` so the compiler cannot turn it into a scalar
// (s_load, scalar-cache) load, which a uniform address would otherwise allow.
//
// Warm-up before timing: a parallel kernel touches every line (fills the shared MALL), then the same
// thread walks min(lines, WARM_STEPS) steps of the chain (fills its own CU's L1 and XCD's L2).
//
// Output (CSV on stdout): footprint_bytes,steps,ns_per_load,cycles_per_load,clock_mhz
// Usage: pchase [steps=20000]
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

constexpr size_t LINE = 128;                    // bytes; MI300 L2 line
constexpr size_t STRIDE = LINE / sizeof(uint32_t);  // elements per line
constexpr uint32_t WARM_STEPS = 1u << 16;

__device__ __forceinline__ uint32_t load_vmem(const uint32_t* p) {
  uint32_t v;
  asm volatile("global_load_dword %0, %1, off\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  return v;
}

__global__ void touch(const uint32_t* buf, size_t lines, uint32_t* sink) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < lines; i += (size_t)gridDim.x * blockDim.x)
    acc += load_vmem(buf + i * STRIDE);
  if (acc == 0xFFFFFFFFu) *sink = acc;  // keep the loads
}

__global__ void chase(const uint32_t* buf, uint32_t warm, uint32_t steps, unsigned long long* out) {
  if (threadIdx.x != 0) return;
  uint32_t idx = 0;
  for (uint32_t i = 0; i < warm; ++i) idx = load_vmem(buf + idx);
  unsigned long long c0 = clock64(), w0 = wall_clock64();
  for (uint32_t i = 0; i < steps; ++i) idx = load_vmem(buf + idx);
  unsigned long long c1 = clock64(), w1 = wall_clock64();
  out[0] = c1 - c0;
  out[1] = w1 - w0;
  out[2] = idx;  // keep the chain live
}

int main(int argc, char** argv) {
  uint32_t steps = argc > 1 ? (uint32_t)atoi(argv[1]) : 20000;
  int wall_khz = 0;
  CHECK(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, 0));
  hipDeviceProp_t prop;
  CHECK(hipGetDeviceProperties(&prop, 0));
  fprintf(stderr, "device %s %s, wall clock %d kHz, CUs %d\n", prop.name, prop.gcnArchName, wall_khz,
          prop.multiProcessorCount);

  std::vector<size_t> sizes;
  for (size_t kb : {8, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384,
                    32768, 65536, 131072, 196608, 262144, 393216, 524288, 1048576, 2097152})
    sizes.push_back(kb * 1024);

  uint32_t* buf = nullptr;
  unsigned long long* out = nullptr;
  uint32_t* sink = nullptr;
  CHECK(hipMalloc(&buf, sizes.back()));
  CHECK(hipMalloc(&out, 3 * sizeof(unsigned long long)));
  CHECK(hipMalloc(&sink, sizeof(uint32_t)));
  std::mt19937_64 rng(12345);

  printf("footprint_bytes,steps,ns_per_load,cycles_per_load,clock_mhz\n");
  for (size_t bytes : sizes) {
    size_t lines = bytes / LINE;
    // Sattolo: a single cycle through all lines in random order.
    std::vector<uint32_t> perm(lines);
    for (size_t i = 0; i < lines; ++i) perm[i] = (uint32_t)i;
    for (size_t i = lines - 1; i > 0; --i) std::swap(perm[i], perm[std::uniform_int_distribution<size_t>(0, i - 1)(rng)]);
    std::vector<uint32_t> host(bytes / sizeof(uint32_t), 0);
    for (size_t i = 0; i < lines; ++i) host[i * STRIDE] = perm[i] * (uint32_t)STRIDE;  // line i -> line perm[i]
    CHECK(hipMemcpy(buf, host.data(), bytes, hipMemcpyHostToDevice));

    hipLaunchKernelGGL(touch, dim3(1024), dim3(256), 0, 0, buf, lines, sink);
    uint32_t warm = (uint32_t)std::min<size_t>(lines, WARM_STEPS);
    hipLaunchKernelGGL(chase, dim3(1), dim3(64), 0, 0, buf, warm, steps, out);
    CHECK(hipDeviceSynchronize());
    unsigned long long r[3];
    CHECK(hipMemcpy(r, out, sizeof(r), hipMemcpyDeviceToHost));
    double ns = (double)r[1] / (wall_khz * 1e3) * 1e9 / steps;
    double cyc = (double)r[0] / steps;
    printf("%zu,%u,%.1f,%.1f,%.0f\n", bytes, steps, ns, cyc, cyc / ns * 1e3);
    fflush(stdout);
  }
  return 0;
}
