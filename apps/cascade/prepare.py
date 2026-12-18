#!/usr/bin/env python3
"""Writes cascade.bin and photo.pgm from an OpenCV cascade of local binary patterns and a photo.
Needs Pillow.

    python3 -I cascade/prepare.py CASCADE.xml PHOTO OUTDIR
"""
import array
import sys
import xml.etree.ElementTree as ET

from PIL import Image

xml, photo, out = sys.argv[1:4]
cascade = ET.parse(xml).getroot().find("cascade")
assert cascade.findtext("featureType").strip() == "LBP"
assert int(cascade.findtext("stageParams/maxDepth")) == 1
subset = (int(cascade.findtext("featureParams/maxCatCount")) + 31) // 32
stages, thresholds = array.array("i"), array.array("f")
nodes, subsets, leaves = array.array("i"), array.array("i"), array.array("f")
for stage in cascade.find("stages"):
    trees = list(stage.find("weakClassifiers"))
    stages.extend((len(nodes) // 3, len(trees)))
    thresholds.append(float(stage.findtext("stageThreshold")) - 1e-5)   # as OpenCV's loader does
    for tree in trees:
        values = [int(v) for v in tree.findtext("internalNodes").split()]
        assert len(values) == 3 + subset
        nodes.extend(values[:3])
        subsets.extend(values[3:])
        leaves.extend(float(v) for v in tree.findtext("leafValues").split())
features = array.array("i")
for feature in cascade.find("features"):
    features.extend(int(v) for v in feature.findtext("rect").split())
with open(out + "/cascade.bin", "wb") as f:
    array.array("i", [int(cascade.findtext("width")), int(cascade.findtext("height")), len(thresholds), len(nodes) // 3,
                      subset, len(features) // 4]).tofile(f)
    for part in (stages, thresholds, nodes, subsets, leaves, features):
        part.tofile(f)
image = Image.open(photo).convert("L")
with open(out + "/photo.pgm", "wb") as f:
    f.write(b"P5\n%d %d\n255\n" % image.size)
    f.write(image.tobytes())
print(len(thresholds), "stages,", len(nodes) // 3, "weak classifiers, photo", image.size)
