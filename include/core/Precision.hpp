#ifndef MRLBM_PRECISION_HPP_
#define MRLBM_PRECISION_HPP_

#include <hip/hip_runtime.h>
#include <cmath>

#if CFG_FP64
using dfloat = double;
#define SIN sin
#define COS cos
#else
using dfloat = float;
#define SIN sinf
#define COS cosf
#endif

#endif
