# rho, ux, uy, uz per node as float32, x fastest (matches geometryFile ordering)

import numpy as np

nx, ny, nz = 256, 256, 256
u0         = 0.05

z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")

kx, ky, kz = 2 * np.pi * x / nx, 2 * np.pi * y / ny, 2 * np.pi * z / nz

ux = u0 * np.sin(kx) * np.cos(ky) * np.cos(kz)
uy = -u0 * np.cos(kx) * np.sin(ky) * np.cos(kz)
uz = np.zeros_like(ux)

rho = 1.0 + (u0 * u0 / 16.0) * (np.cos(2 * kx) + np.cos(2 * ky)) * (2 + np.cos(2 * kz))

field = np.stack([rho, ux, uy, uz], axis=-1).astype(np.float32)
field.tofile("taylorGreen.raw")

print(f"{field.size} float32 values, u_max = {np.abs(ux).max():.4f}")
