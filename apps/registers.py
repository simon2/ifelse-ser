#!/usr/bin/env python3
"""Runs the OptiX programs of the applications with the default register limit of OptiX, 128 per
thread, and with 255, and writes times and counters of both. A program that needs more than the
limit keeps values in memory; with more than 128 registers an SM holds 8 warps instead of 16.

    ./registers.py [APP ...]      default: all applications; on the machine with the GPU, after
                                  check.sh has built them
Environment: TRIALS (default 9), LIMITS (default "0 255"; 0 is the default of OptiX), OPTIX, ARCH,
CUDA_HOME as in twoway/sweep.sh; DATA, the directory with the point sets of treewalk/ (default
treewalk/data).
Output in ../results/<host>-<timestamp>-registers/: registers.csv, one line per application, path
and limit: the time per launch in ms (of the CUDA paths too, as a check that the machine runs at
the same speed), and per OptiX launch the GPU time, the warp instructions, those that read and
write local memory, active threads per warp instruction and active warps per SM. Quicksilver is
the sum of its first 48 tracking launches, its time is the GPU time.
"""
import csv
import os
import pathlib
import re
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
ENV = dict(os.environ)
ENV.setdefault("CUDA_HOME", "/usr/local/cuda-13.4")
ENV["PATH"] = ENV["CUDA_HOME"] + "/bin:" + ENV["PATH"]
DATA = ENV.get("DATA", str(ROOT / "treewalk/data"))
TRIALS = ENV.get("TRIALS", "9")
LIMITS = ENV.get("LIMITS", "0 255").split()
SHARED = ("poisson polygon geodesic igamma steam impvol cascade gasoptics transit kepler setjoin lattice "
          "flow delaunay").split()


def commands():
    """name -> (directory, command, extra environment)"""
    c = {}
    for name in SHARED:
        c[name] = (".", [f"./{name}/bench", name, "0", "file", "256", TRIALS], {})
    c["twoway"] = ("twoway", ["./twoway_bench", "raygen.ptx", "hitmiss.ptx", "1048576", "2048", "alternating", TRIALS], {})
    c["skew"] = ("skew", ["./skew_bench", "raygen.ptx", "hitmiss.ptx", "1048576", "32", "eq", "1024", "1024", "shuffled", TRIALS], {})
    for model in ("small", "large"):
        c["xsbench:" + model] = ("xsbench", ["./xs_bench", "raygen.ptx", model, "17000000", "unionized", "256", TRIALS, "hitmiss.ptx"], {})
        c["rsbench:" + model] = ("rsbench", ["./rs_bench", "raygen.ptx", model, "10200000", "256", "3", "hitmiss.ptx"], {})
    c["mcml"] = ("mcml", ["./mc_bench", "raygen.ptx", "cube", "1048576", "16", TRIALS, "hitmiss.ptx"], {})
    c["pilots:lorenz"] = ("pilots", ["./pilot_bench", "raygen.ptx", "lorenz", "512", "128", TRIALS, "lorenz_hitmiss.ptx"], {})
    c["swalign"] = ("swalign", ["./sw_bench", "raygen.ptx", "data/uniprot_sprot.swdb", "262144", "3072", "P01008", "interleaved",
                                "2", "3", "2048", "hitmiss.ptx"], {})
    for name, file, n, interval in (("bigcross", DATA + "/bigcross.bin", "2000000", "32"),
                                    ("wave", DATA + "/wave.bin", "200000", "256"), ("susy", DATA + "/susy.bin", "500000", "256")):
        c["treewalk:" + name] = ("treewalk", ["./nn_bench", "nn_raygen.ptx", file, n, interval, "3", "8", "256",
                                              "nn_hitmiss.ptx"], {})
    return c


def times(text):
    """The paths of a result line in launch order with their times."""
    rows = [r for r in csv.reader(text.splitlines()) if len(r) > 4]
    head, first = rows[0], rows[1]
    return [(h[:-3], float(v)) for h, v in zip(head, first) if re.match(r"(cuda|raygen|rt)\w*_ms$", h)]


METRICS = {"gpu_time": "gpu__time_duration.sum", "warp_inst": "smsp__inst_executed.sum", "thread_inst": "smsp__thread_inst_executed.sum",
           "local_ld": "smsp__inst_executed_op_local_ld.sum", "local_st": "smsp__inst_executed_op_local_st.sum",
           "warps": "sm__warps_active.avg.per_cycle_active"}


def counters(command, cwd, env, count):
    out = subprocess.run(["ncu", "--metrics", ",".join(METRICS.values()), "--print-units", "base", "--kernel-name", "optixLaunch",
                          "-c", str(count), "--kill", "1"] + command, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    launches = []
    for line in out.splitlines():
        if re.search(r"Context \d+, .*Device \d+", line):
            launches.append({})
        for key, metric in METRICS.items():
            m = re.match(r"\s*" + re.escape(metric) + r"\s.*?([\d.,e+]+)\s*$", line)
            if m and launches:
                launches[-1][key] = float(m[1].replace(",", ""))
    return launches


def main():
    table = commands()
    wanted = sys.argv[1:] or list(table) + ["quicksilver"]
    names = [n for w in wanted for n in (list(table) + ["quicksilver"]) if n == w or n.startswith(w + ":")]
    out = ROOT / "../results" / f"{socket.gethostname().split('.')[0]}-{time.strftime('%Y%m%d-%H%M%S')}-registers"
    out.mkdir(parents=True)
    fields = ["app", "path", "limit", "ms", *METRICS]
    with open(out / "registers.csv", "w", newline="") as f, open(out / "run.err", "w") as err:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        for name in names:
            for limit in LIMITS:
                env = dict(ENV, MAX_REGISTERS=limit)
                if name == "quicksilver":
                    src = ROOT / "quicksilver/upstream/src"
                    run = ["./qs", "-i", "../Examples/CORAL2_Benchmark/Problem1/Coral2_P1.inp"] + "-X 32 -Y 32 -Z 32 -x 32 -y 32 -z 32 -n 1310720 -b 1".split()
                    for path in ("plain", "ser", "hm_ser"):
                        got = counters(run, src, dict(env, QS_PTX=f"{src}/qs_{path}.ptx"), 48)
                        row = {k: sum(x[k] for x in got) for k in METRICS}
                        row["warps"] /= len(got)
                        w.writerow({"app": name, "path": path, "limit": limit, "ms": row["gpu_time"] / 1e6, **row})
                    f.flush()
                    continue
                directory, command, extra = table[name]
                env.update(extra)
                done = subprocess.run(command, cwd=ROOT / directory, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                err.write(f"== {name}, limit {limit}\n{done.stderr}")
                if done.returncode:
                    print(name, limit, "failed", file=sys.stderr)
                    continue
                paths = times(done.stdout)
                optix = [p for p, _ in paths if not p.startswith("cuda")]
                got = dict(zip(optix, counters(command, ROOT / directory, env, len(optix))))
                for path, ms in paths:
                    w.writerow({"app": name, "path": path, "limit": limit, "ms": ms, **got.get(path, {})})
                f.flush()
            print(name, "done", flush=True)
    print("results in", out)


if __name__ == "__main__":
    main()
