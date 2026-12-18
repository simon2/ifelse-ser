#!/usr/bin/env python3
"""Writes data/polygons.bin and data/places.bin from the Natural Earth and GeoNames downloads.

    python3 -I polygon/prepare.py COUNTRIES.geojson PLACES.txt OUTDIR
"""
import array
import json
import sys

geojson, places, out = sys.argv[1:4]
codes, ring_begin, vertex_begin, xy = bytearray(), array.array("I", [0]), array.array("I", [0]), array.array("d")
with open(geojson, encoding="utf-8") as f:
    features = json.load(f)["features"]
for feature in features:
    geometry = feature["geometry"]
    parts = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    code = feature["properties"]["ISO_A2_EH"].encode()[:2].ljust(2, b"-")
    for polygon in parts:
        for ring in polygon:
            for vertex in ring:
                xy.extend(vertex[:2])
            vertex_begin.append(len(xy) // 2)
        ring_begin.append(len(vertex_begin) - 1)
        codes += code
with open(out + "/polygons.bin", "wb") as f:
    array.array("I", [len(ring_begin) - 1, len(vertex_begin) - 1, len(xy) // 2]).tofile(f)
    f.write(codes)
    ring_begin.tofile(f)
    vertex_begin.tofile(f)
    xy.tofile(f)

points, place_codes = array.array("d"), bytearray()
with open(places, encoding="utf-8") as f:
    for line in f:
        field = line.split("\t")
        points.extend((float(field[5]), float(field[4])))
        place_codes += field[8].encode()[:2].ljust(2, b"-")
with open(out + "/places.bin", "wb") as f:
    array.array("I", [len(points) // 2]).tofile(f)
    points.tofile(f)
    f.write(place_codes)
print(len(ring_begin) - 1, "polygons,", len(xy) // 2, "vertices,", len(points) // 2, "places")
