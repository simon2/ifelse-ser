#!/usr/bin/env python3
"""Turns the kernel scenarioA of gpussjoin and its function `intersection` into one function
for host and device: one thread takes a set and compares it with all its candidates. The loops
stay as they are. The kernel can either mark or count the pairs that are similar enough; here
it counts them and returns the count, without the sum over the block. gpussjoin is under the
GNU General Public License 3, and so is the header this script writes, which is why neither is
part of this repository.

    python3 -I setjoin/port.py scenarios.cu functions.hxx OUT.h
"""
import re
import sys

scenarios, functions = open(sys.argv[1]).read(), open(sys.argv[2]).read()


def definition(text, start):
    i = text.index(start)
    return text[i:text.index("\n}", i) + 3]


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


intersection = definition(functions, "__forceinline__ __device__  unsigned int intersection(")
intersection = intersection.replace("__forceinline__ __device__  ", "HD ").replace("unsigned int* ", "const unsigned int* ")
minimum = definition(functions, "__forceinline__ __device__  int myMin(").replace("__forceinline__ __device__  ", "HD ")
body = definition(scenarios, "__global__ void scenarioA(")
body = body[body.index("{"):]
body = once(body, "    extern __shared__ unsigned int counts[];\n", "")
body = re.sub(r"    unsigned int globalID = .*?;[^\n]*\n", "", body)
body = once(body, "return; // has no candidates", "return 0; // has no candidates")
i = body.index("            if (aggregate) {")
body = body[:i] + "            counter++;\n" + body[body.index("        }\n    }\n    if (aggregate) {", i):]
body = body[:body.index("    if (aggregate) {")] + "    return counter;\n}\n"
body = body.replace(".tokens.array", ".tokens")
with open(sys.argv[3], "w") as out:
    out.write(f"""// Written by setjoin/port.py from gpussjoin (https://github.com/chribell/gpussjoin),
// GNU General Public License 3.
#pragma once
#include <cmath>
#include "hd.h"

struct DeviceCollection {{ const unsigned int* tokens; const unsigned int* starts; const unsigned int* sizes; }};
struct DeviceCandidates {{ const unsigned int* candidates; const unsigned int* probes; const unsigned int* starts; const unsigned int* sizes; }};

{intersection}
{minimum}
HD unsigned int scenarioA(const DeviceCollection& indexedCollection, const DeviceCollection& probeCollection,
                          const DeviceCandidates& candidates, double threshold, unsigned int globalID)
{body}""")
