#ifndef MRLBM_FIELDS_HPP_
#define MRLBM_FIELDS_HPP_

#include "core/Domain.hpp"

__constant__ dfloat REGION_VELOCITY[3 * 256];

inline void setRegionVelocity(const dfloat *v)
{
    hipMemcpyToSymbol(REGION_VELOCITY, v, 3 * 256 * sizeof(dfloat));
}
#include <cstdint>

struct Force
{
    dfloat x_t30 = 0.0;
    dfloat y_t30 = 0.0;
    dfloat z_t30 = 0.0;
};

struct Fields
{
    dfloat  *mom          = nullptr;
    uint8_t *region       = nullptr;
    uint8_t *bulk         = nullptr;
    uint8_t *blockIsSolid = nullptr;
    uint8_t *blockIsBulk  = nullptr;
};

#endif
