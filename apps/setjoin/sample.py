#!/usr/bin/env python3
"""Reads the compressed DBLP bibliography from stdin and writes authors and title of COUNT
publications, drawn at random with a fixed seed, one per line.

    curl -s https://dblp.org/xml/release/... | python3 -I setjoin/sample.py COUNT > dblp.txt
"""
import gzip
import html
import random
import re
import sys

count, rng = int(sys.argv[1]), random.Random(2026)
kinds = "article|inproceedings|proceedings|book|incollection|phdthesis|mastersthesis"
end, field, tag = re.compile(f"</(?:{kinds})>"), re.compile(r"<(author|title)\b[^>]*>(.*?)</\1>"), re.compile("<[^>]*>")
kept, seen, parts = [], 0, []
for line in gzip.open(sys.stdin.buffer, "rt", encoding="latin-1"):
    # One publication may start on the line on which the last one ends.
    for k, piece in enumerate(end.split(line)):
        if k > 0 and parts:
            seen += 1
            slot = len(kept) if len(kept) < count else rng.randrange(seen)
            if slot < count:
                text = " ".join(parts)
                if slot == len(kept):
                    kept.append(text)
                else:
                    kept[slot] = text
            parts = []
        parts += [m.group(2) for m in field.finditer(piece)]
for text in kept:
    print(" ".join(html.unescape(tag.sub("", text)).split()))
print(seen, "publications read", file=sys.stderr)
