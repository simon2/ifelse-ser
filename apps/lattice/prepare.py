#!/usr/bin/env python3
"""Writes rock.bin, one byte per cell (1 solid, 0 pore), from the scan of a Berea sandstone, a
TIFF file of 400 images of 400 x 400. Needs Pillow.

    python3 -I lattice/prepare.py berea.tif OUTDIR
"""
import sys

from PIL import Image

scan, cells = Image.open(sys.argv[1]), bytearray()
for k in range(scan.n_frames):
    scan.seek(k)
    cells += scan.convert("L").tobytes()
assert len(cells) == 400 ** 3 and len(set(cells)) == 2
# The rock has far more solid than pore space.
solid = max(set(cells), key=cells.count)
cells = cells.translate(bytes(1 if v == solid else 0 for v in range(256)))
with open(sys.argv[2] + "/rock.bin", "wb") as f:
    f.write(cells)
print(f"{scan.n_frames} images, pore space {1 - sum(cells) / len(cells):.3f}")
