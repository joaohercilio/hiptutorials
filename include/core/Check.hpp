#ifndef MRLBM_CHECK_HPP_
#define MRLBM_CHECK_HPP_

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(cmd)                                             \
    do {                                                           \
        if (cmd != hipSuccess) {                                   \
            printf("HIP error %s:%d: %s\n", __FILE__, __LINE__,    \
                   hipGetErrorString(cmd));                        \
            exit(EXIT_FAILURE);                                    \
        }                                                          \
    } while (0)

#endif
