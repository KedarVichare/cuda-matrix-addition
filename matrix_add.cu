#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = call;                                        \
    if (err != cudaSuccess) {                                      \
        printf("CUDA error %s:%d: %s\n",                           \
               __FILE__, __LINE__, cudaGetErrorString(err));       \
        exit(1);                                                   \
    }                                                              \
} while(0)

static constexpr int N = 1024;
static constexpr int BLOCK = 16;

__global__ void matAdd2D(const float* A, const float* B, float* C, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < width && col < width) {
        int idx = row * width + col;
        C[idx] = A[idx] + B[idx];
    }
}

int main() {
    const int width = N;
    const size_t bytes = (size_t)width * width * sizeof(float);

    float *hA = (float*)malloc(bytes);
    float *hB = (float*)malloc(bytes);
    float *hC = (float*)malloc(bytes);

    if (!hA || !hB || !hC) {
        printf("Host malloc failed\n");
        return 1;
    }

    for (int r = 0; r < width; r++) {
        for (int c = 0; c < width; c++) {
            int idx = r * width + c;
            hA[idx] = 1.0f;
            hB[idx] = 2.0f;
            hC[idx] = 0.0f;
        }
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    dim3 block(BLOCK, BLOCK);
    dim3 grid((width + BLOCK - 1) / BLOCK, (width + BLOCK - 1) / BLOCK);

    printf("Matrix addition: %dx%d\n", width, width);
    printf("blockDim = (%d, %d), gridDim = (%d, %d)\n",
           block.x, block.y, grid.x, grid.y);
    printf("Total threads: %d\n", grid.x * grid.y * block.x * block.y);

    matAdd2D<<<grid, block>>>(dA, dB, dC, width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < width * width; i++) {
        float err = fabsf(hC[i] - 3.0f);
        if (err > max_err) max_err = err;
    }

    printf("Max error: %.6e\n", max_err);
    printf("Sample: C[0]=%.1f, C[1]=%.1f, C[1024]=%.1f\n",
           hC[0], hC[1], hC[1024]);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    free(hA); free(hB); free(hC);

    return 0;
}
