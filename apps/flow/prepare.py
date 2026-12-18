#!/usr/bin/env python3
"""Writes first.pgm and second.pgm, the two photos in grey. Needs Pillow.

    python3 -I flow/prepare.py FIRST.png SECOND.png OUTDIR
"""
import sys

from PIL import Image

for path, name in zip(sys.argv[1:3], ("first", "second")):
    image = Image.open(path).convert("L")
    with open(f"{sys.argv[3]}/{name}.pgm", "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % image.size)
        f.write(image.tobytes())
print("photos", image.size)
