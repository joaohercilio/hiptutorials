#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                   \
    do {                                                                  \
        hipError_t err = (call);                                          \
        if (err != hipSuccess) {                                          \
            printf("HIP runtime error in %s:%d: %s\n", __FILE__, __LINE__,\
                   hipGetErrorString(err));                               \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

__global__ void add(const int *a, const int *b, int *c, const int n) {
    const int i = static_cast<int> (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    constexpr int n = 1024;
    constexpr size_t bytes = n * sizeof(int);

    // Arrays no host (CPU)
    std::vector<int> a(n), b(n), c(n);
    for (int i = 0; i < n; i++) {
        a[i] = i;
        b[i] = 2 * i;
    }

    // Arrays no device (GPU)
    int *d_a, *d_b, *d_c;
    HIP_CHECK(hipMalloc(&d_a, bytes));
    HIP_CHECK(hipMalloc(&d_b, bytes));
    HIP_CHECK(hipMalloc(&d_c, bytes));

    // Copia host -> device
    HIP_CHECK(hipMemcpy(d_a, a.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, b.data(), bytes, hipMemcpyHostToDevice));

    // Lança o kernel na GPU
    add<<<n/256, 256>>>(d_a, d_b, d_c, n);
    // O lancamento e assincrono e nao retorna erro por si: hipGetLastError pega
    // falhas no lancamento, hipDeviceSynchronize pega falhas durante a execucao.
    HIP_CHECK(hipGetLastError());

    // Copia device -> host
    HIP_CHECK(hipMemcpy(c.data(), d_c, bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipDeviceSynchronize());

    // Confere o resultado
    for (int i = 0; i < n; i++) {
        if (c[i] != a[i] + b[i]) {
            printf("Erro no indice %d: esperado %d, obtido %d\n", i, a[i] + b[i], c[i]);
            break;
        }
    }
    printf("c[0]=%d c[n-1]=%d\n", c[0], c[n-1]);

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_c));
    return 0;
}
