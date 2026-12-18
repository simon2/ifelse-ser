#!/usr/bin/env python3
"""Turns two source files of batman into one header for host and device: the loop body of
_quadratic_ld.c, the brightness of a star behind a planet, and that of _rsky.c, the distance of
the two in the sky. The formulas and the branches stay as they are; a result is returned
instead of stored in an array. batman is under the GNU General Public License 3, and so is the
header this script writes, which is why neither is part of this repository.

    python3 -I transit/port.py _quadratic_ld.c _rsky.c OUT.h
"""
import re
import sys


def function(text, name):
    """The definition (not the declaration) of a function."""
    i = re.search(r"^inline double " + name + r"\([^;{]*\)[^;{]*\{", text, re.M).start()
    return text[i:text.index("\n}", i) + 3].replace("inline double", "HD double", 1)


def loop_body(text, array, first):
    """What the loop over the array does for one element, from the line `first` on."""
    i = text.index(first)
    body = text[i:text.index("\n    return PyArray_Return" if array == "f_array" else "\n\treturn PyArray_Return", i)]
    body = body[:body.rindex("}")]
    body, stored = re.subn(array + r"\[i\] = (.*?);", r"return \1;", body, flags=re.S)
    assert stored
    return re.sub(r"return ([^;]*);\s*continue;", r"return \1;", body)


ld, sky = open(sys.argv[1]).read(), open(sys.argv[2]).read()
ellpic = re.sub(r"#ifndef _OPENACC.*?#endif\n", "", function(ld, "ellpic_bulirsch"), flags=re.S)
anomaly = re.sub(r"if \(ii >= maxiter\)\s*\{.*?\}", "", function(sky, "getE"), flags=re.S)
with open(sys.argv[3], "w") as out:
    out.write(f"""// Written by transit/port.py from batman (https://github.com/lkreidberg/batman),
// Copyright (C) 2015 Laura Kreidberg, GNU General Public License 3 or later.
#pragma once
#include <cmath>
#include "hd.h"
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#define MAX(x, y) (((x) > (y)) ? (x) : (y))

{ellpic}
{function(ld, "ellec")}
{function(ld, "ellk")}
HD double quadratic_ld(double d, const double p, const double c1, const double c2) {{
        const double omega = 1.0 - c1/3.0 - c2/6.0;
        const double tol = 1.0e-14;
        double kap0 = 0.0, kap1 = 0.0;
        double lambdad, lambdae, etad;
{loop_body(ld, "f_array", "        // allow for negative impact parameters")}
}}

{anomaly}
HD double rsky(double t, double tc, double per, double a, double inc, double ecc, double omega, int transittype) {{
\tconst double n = 2.*M_PI/per, BIGD = 100.;
\tconst int f_only = 0;
{loop_body(sky, "output_array", "		//calculates time of periastron passage")}
}}
""")
