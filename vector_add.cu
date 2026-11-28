#include <cstdio>
#include <cuda/cmath>
#include <cuda_runtime.h>

void gpu_info(const int device = 0)
{
    // https://docs.nvidia.com/cuda/cuda-runtime-api/
    cudaDeviceProp prop;
    auto error = cudaGetDeviceProperties(&prop, device);
    if (error != cudaSuccess)
    {
        printf("cudaGetDeviceProperties failed with: %s\n", cudaGetErrorString(error));
        return;
    }
    printf("GPU: %s\n", prop.name);
    printf("SMs: %d, compute %d.%d, global mem: %.1f GB\n", prop.multiProcessorCount, prop.major, prop.minor,
           prop.totalGlobalMem / 1e9);
}

__global__ void add(const float *v1, const float *v2, float *result, int vector_length)
{
    const int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < vector_length)
    {
        result[i] = v1[i] + v2[i];
    }
}

// nvcc --std=c++17 vector_add.cu -o vector_add && time ./vector_add
// compute-sanitizer ./vector_add
int main()
{
    printf("My CUDA journey\n");
    gpu_info(0);

    constexpr int N = 1 << 20; // 1 M elements
    float *v1 = new float[N];
    float *v2 = new float[N];
    float *result = new float[N];

    for (int i = 0; i != N; ++i)
    {
        v1[i] = 1.0f;
        v2[i] = 2.0f;
    }

    float *d_v1, *d_v2, *d_result;
    cudaMalloc(&d_v1, N * sizeof(float));
    cudaMalloc(&d_v2, N * sizeof(float));
    cudaMalloc(&d_result, N * sizeof(float));
    cudaMemcpy(d_v1, v1, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v2, v2, N * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = cuda::ceil_div(N, threads);
    add<<<blocks, threads>>>(d_v1, d_v2, d_result, N);

    // Wait for the kernel to complete execution
    auto error = cudaDeviceSynchronize();
    if (error != cudaSuccess)
    {
        printf("kernel failed: %s\n", cudaGetErrorString(error));
    }

    cudaMemcpy(result, d_result, N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("result[0]=%f result[N-1]=%f (expect 3)\n", result[0], result[N - 1]);
}