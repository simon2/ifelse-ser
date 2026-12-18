#!/usr/bin/env python3
"""Turns lines of text into sets and writes them to sets.bin, as the study of set similarity
joins by Mann, Augsten and Bouros does for DBLP: capital letters and digits only, every three
neighbouring characters are a token, and the k-th copy of a token in a line is a token of its
own. Tokens are numbered from rare to frequent, the sets are sorted by size, equal lines count
once.

    python3 -I setjoin/prepare.py dblp.txt OUTDIR
"""
import array
import collections
import re
import sys

lines = sorted({re.sub(r"[^A-Z0-9]+", " ", line.upper()).strip() for line in open(sys.argv[1], encoding="utf-8")})
sets = []
for line in lines:
    seen = collections.Counter()
    tokens = []
    for k in range(len(line) - 2):
        gram = line[k:k + 3]
        tokens.append((gram, seen[gram]))
        seen[gram] += 1
    if tokens:
        sets.append(tokens)
frequency = collections.Counter(t for s in sets for t in s)
number = {t: i for i, (t, _) in enumerate(sorted(frequency.items(), key=lambda item: (item[1], item[0])))}
sets = sorted((sorted(number[t] for t in s) for s in sets), key=lambda s: (len(s), s))
with open(sys.argv[2] + "/sets.bin", "wb") as f:
    array.array("I", [len(sets), sum(map(len, sets)), len(number)]).tofile(f)
    array.array("I", map(len, sets)).tofile(f)
    for s in sets:
        array.array("I", s).tofile(f)
print(len(sets), "sets,", len(number), "different tokens, mean size", sum(map(len, sets)) / len(sets))
