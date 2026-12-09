// bwsweep.cu - native DRAM bandwidth + spill detector.
// Build: build3.cmd   Run: bwsweep.exe 0.25 0.5 1 2   (GiB per buffer, footprint = 2x)
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void k_copy(const float4 *__restrict__ a, float4 *__restrict__ c, size_t n4) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t s = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += s) c[i] = a[i];
}
__global__ void k_read(const float4 *__restrict__ a, float *__restrict__ o, size_t n4) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t s = (size_t)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (; i < n4; i += s) { float4 x = a[i]; acc += x.x + x.y + x.z + x.w; }
    if (acc == 12345.678f) o[0] = acc;
}
__global__ void k_nop(float *o) { if (blockIdx.x == 999999) o[0] = 1.f; }

int main(int argc, char **argv) {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
    printf("device=%s sm_%d%d SMs=%d globalMem=%.1f GiB free=%.1f GiB\n\n",
           p.name, p.major, p.minor, p.multiProcessorCount,
           p.totalGlobalMem / 1073741824.0, f / 1073741824.0);

    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float *o; cudaMalloc(&o, 4);
    k_nop<<<1, 32>>>(o); cudaDeviceSynchronize();
    cudaEventRecord(a); for (int i = 0; i < 100; i++) k_nop<<<1, 32>>>(o); cudaEventRecord(b);
    cudaEventSynchronize(b); float t100; cudaEventElapsedTime(&t100, a, b);
    printf("empty-kernel launch: %.4f ms each\n\n", t100 / 100);

    int grid = p.multiProcessorCount * 32, block = 256, iters = 20;
    printf("%8s %10s %11s %11s %12s %10s\n",
           "GiB/buf", "footprint", "copy_GBs", "read_GBs", "memcpy_GBs", "copy_ms");
    for (int ai = 1; ai < argc; ai++) {
        double gib = atof(argv[ai]);
        size_t bytes = (size_t)(gib * (1 << 30));
        size_t n4 = bytes / sizeof(float4);
        float4 *A = nullptr, *C = nullptr;
        if (cudaMalloc(&A, bytes) != cudaSuccess || cudaMalloc(&C, bytes) != cudaSuccess) {
            printf("%8.2f   malloc failed: %s\n", gib, cudaGetErrorString(cudaGetLastError()));
            cudaFree(A); cudaFree(C); continue;
        }
        cudaMemset(A, 1, bytes);

        k_copy<<<grid, block>>>(A, C, n4); cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iters; i++) k_copy<<<grid, block>>>(A, C, n4);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float cms; cudaEventElapsedTime(&cms, a, b); cms /= iters;

        cudaEventRecord(a);
        for (int i = 0; i < iters; i++) k_read<<<grid, block>>>(A, o, n4);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float rms; cudaEventElapsedTime(&rms, a, b); rms /= iters;

        cudaEventRecord(a);
        for (int i = 0; i < iters; i++) cudaMemcpy(C, A, bytes, cudaMemcpyDeviceToDevice);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float mms; cudaEventElapsedTime(&mms, a, b); mms /= iters;

        printf("%8.2f %8.2f GiB %11.1f %11.1f %12.1f %10.3f\n", gib, 2 * gib,
               2.0 * bytes / (cms / 1e3) / 1e9, 1.0 * bytes / (rms / 1e3) / 1e9,
               2.0 * bytes / (mms / 1e3) / 1e9, cms);
        cudaFree(A); cudaFree(C);
    }
    printf("\na row near 25-30 GB/s means the driver spilled that buffer to host memory (PCIe speed)\n");
    return 0;
}
