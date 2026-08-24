# 0 = fluid, 1 = cylinder (region.1 in the dict)

import numpy as np

nx, ny, nz = 256, 128, 8
radius     = 12
cx, cy     = 64, 64

x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
disk = ((x - cx) ** 2 + (y - cy) ** 2 < radius ** 2).astype(np.uint8)

solid = np.repeat(disk[np.newaxis, :, :], nz, axis=0)
solid.tofile("cylinder.raw")

print(f"{solid.sum()} solid cells of {solid.size}")
