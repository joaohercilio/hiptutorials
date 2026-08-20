#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include <random>

#define N 4
#define BLOCK_SIZE 2

__global__ static void vectorAdd(float *c, const float *a, const float *b) {
    const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (id < N)
        c[id] = a[id] + b[id];
}

__global__ void matrixMultiply(int *a, int *b, int *c, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int sum = 0;

    if ( col < n && row < n ) {
        for (int i = 0; i < n; i++) {
            sum += a[row * n + i] * b[i * n + col];
        }
        c[row * n + col] = sum;
    }
}

int main() {

    /*
    // <<< number of blocks , number of threads >>>
    gpuHello<<<4,4>>>();
    hipDeviceSynchronize();
    */

    std::vector<int> a(N*N), b(N*N), c(N*N);
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            a[i*N +j] = rand() % 10;
        }
    }
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            b[i*N +j] = rand() % 10;
        }
    }

    int *d_a, *d_b, *d_c;

    hipMalloc(reinterpret_cast<void**>(&d_a), sizeof(int) * N*N);
    hipMalloc(reinterpret_cast<void**>(&d_b), sizeof(int) * N*N);
    hipMalloc(reinterpret_cast<void**>(&d_c), sizeof(int) * N*N);

    hipMemcpy(d_a, a.data(), sizeof(int) * N*N, hipMemcpyHostToDevice);
    hipMemcpy(d_b, b.data(), sizeof(int) * N*N, hipMemcpyHostToDevice);

    dim3 threadsPerBlock (BLOCK_SIZE, BLOCK_SIZE);
    int n_blocks = ceil(N/BLOCK_SIZE);

    dim3 blocksPerGrid(n_blocks, n_blocks);

    matrixMultiply<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, N);

    hipDeviceSynchronize();

    hipMemcpy(c.data(), d_c, sizeof(int) * N*N, hipMemcpyDeviceToHost);

    hipFree(d_a);
    hipFree(d_b);
    hipFree(d_c);

    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            printf("%d ", c[i*N + j]);
        }
        printf("\n");
    }

    return 0;
}

/*
-------> Thread hierarchy

Thread
    Created by a process
    Each has its own set of registers when mapped to a GPU core
    GPUs are designed to execute millions of threads

Warp/Wavefronts: 1 ~ 64 threads
    Groups of threads with consecutive indexes are bundled into warps
    Threads into a warp are executed in a way that all of them
     execute the same instruction at one time
    Usually, is what programmers care when tuning perfomance

Block: 1 ~ 16 wavefronts
    When the kernel is launched, blocks get mapped onto the compute units
     of the GPU (a core),
    One block is mapped to one CU, but one CU can hold more than one block
    Threads in the same block can comunicate with shared memory

Grid: collection of blocks
    The entire kernel launch is executed as one grid wich is mapped onto
     the entire GPU, i.e., a grid is an instance of a kernel execution

    Grids can be organized as 1D, 2D or 3D structures
    Similarly, threads and blocks can be organized as 1D, 2D or 3D structures

-------> Thread indexing

Built-in variables
    blockIdx.x, blockIdx.y, blockIdx.z
    Block (0,1): blockIdx.x = 0, blockIdx.y = 1

    threadIdx.x, threadIdx.y, threadIdx.z

    blockDim.x, blockDim.y, blockDim.z

    Consider 4 blocks, each with 4 threads
                4           0-3         0-3
    int i = blockDim.x * blockDim.x + threadIdx.x

*/