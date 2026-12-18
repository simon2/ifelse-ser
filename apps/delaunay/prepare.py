#!/usr/bin/env python3
"""Writes the mesh file: the solid cells next to a pore in a cube of 80 cells of the CT image of
lattice/, the pairs of neighbouring tetrahedra of their Delaunay mesh, and for a sample of the
pairs the exact answer of the test. Needs numpy and scipy.

    python -I delaunay/prepare.py lattice/data/rock.bin OUT.bin
"""
import sys
from fractions import Fraction

import numpy as np
from scipy.spatial import Delaunay

solid = np.fromfile(sys.argv[1], np.uint8).reshape(400, 400, 400)[:82, :82, :82] != 0
beside_pore = np.zeros_like(solid)
for axis in range(3):
    for step in (1, -1):
        beside_pore |= ~np.roll(solid, step, axis)
points = np.argwhere((solid & beside_pore)[1:-1, 1:-1, 1:-1]).astype(np.float64)
mesh = Delaunay(points, qhull_options="Qbb Qc Qz Q12 Qt")
tets, neighbours = mesh.simplices, mesh.neighbors
t, face = np.nonzero(neighbours > np.arange(len(tets))[:, None])      # every inner face once
other = neighbours[t, face]
opposite = np.array(tets[other])
shared = (opposite[:, :, None] == tets[t][:, None, :]).any(axis=2)
assert (shared.sum(axis=1) == 3).all()
corner = opposite[np.arange(len(t)), np.argmin(shared, axis=1)]
pairs = np.column_stack((tets[t], corner)).astype(np.int32)
# The test expects the first four points in an order that gives them a positive volume.
a, b, c, d = (points[pairs[:, k]] for k in range(4))
volume = np.einsum("ij,ij->i", a - d, np.cross(b - d, c - d))
flip = volume < 0
pairs[flip, 0], pairs[flip, 1] = pairs[flip, 1].copy(), pairs[flip, 0].copy()


def exact_side(p):
    q = [[Fraction(float(x)) for x in points[k]] for k in p]
    m = [[q[r][s] - q[4][s] for s in range(3)] for r in range(4)]
    m = [row + [row[0] ** 2 + row[1] ** 2 + row[2] ** 2] for row in m]

    def det3(r, s):
        return (m[r[0]][s[0]] * (m[r[1]][s[1]] * m[r[2]][s[2]] - m[r[1]][s[2]] * m[r[2]][s[1]])
                - m[r[0]][s[1]] * (m[r[1]][s[0]] * m[r[2]][s[2]] - m[r[1]][s[2]] * m[r[2]][s[0]])
                + m[r[0]][s[2]] * (m[r[1]][s[0]] * m[r[2]][s[1]] - m[r[1]][s[1]] * m[r[2]][s[0]]))
    det = sum((-1) ** (r + 3) * m[r][3] * det3([x for x in range(4) if x != r], (0, 1, 2)) for r in range(4))
    return (det > 0) - (det < 0)


# Half of the sample at random, half where plain arithmetic gives the smallest determinants.
e = points[pairs[:, 4]]
m = np.stack([points[pairs[:, k]] - e for k in range(4)], axis=1)
m = np.concatenate((m, (m ** 2).sum(axis=2, keepdims=True)), axis=2)
size = np.abs(np.linalg.det(m)) / (np.linalg.norm(m, axis=2).prod(axis=1) + 1e-300)
sample = np.unique(np.concatenate((np.random.default_rng(2026).choice(len(pairs), 10000, replace=False), np.argsort(size)[:10000])))
sides = np.array([exact_side(pairs[k]) for k in sample], np.int32)
with open(sys.argv[2], "wb") as f:
    np.array([len(points), len(pairs), len(sample)], np.uint32).tofile(f)
    points.tofile(f)
    pairs.tofile(f)
    sample.astype(np.uint32).tofile(f)
    sides.tofile(f)
print(len(points), "points,", len(tets), "tetrahedra,", len(pairs), "pairs; sample: inside", (sides > 0).sum(), "on the sphere", (sides == 0).sum())
