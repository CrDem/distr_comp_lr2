# Usage: python bench.py  -> time.png, speedup.png, efficiency.png
import os
import subprocess

import matplotlib.pyplot as plt

SIZES = [500, 1000, 2000]  # interior grid N x N
THREADS = [1, 2, 4, 8, 16, 32]
ITERS = 100  # fixed number of iterations (eps = 0)
RUNS = 3  # best of RUNS

subprocess.run(["g++", "-O2", "-fopenmp", "-o", "dirichlet", "dirichlet.cpp"], check=True)

times = {}
for n in SIZES:
    for t in THREADS:
        env = {**os.environ, "OMP_NUM_THREADS": str(t)}
        runs = []
        for _ in range(RUNS):
            r = subprocess.run(["./dirichlet", str(n), "0", str(ITERS)], capture_output=True,
                               env=env, text=True, check=True)
            runs.append(float(r.stdout.split()[1]))
        times[n, t] = min(runs)
        print(f"N={n} threads={t} time={times[n, t]:.4f}")

metrics = {
    "time": ("Time, s", lambda n, t: times[n, t]),
    "speedup": ("Speedup", lambda n, t: times[n, 1] / times[n, t]),
    "efficiency": ("Efficiency", lambda n, t: times[n, 1] / times[n, t] / t),
}
for name, (label, f) in metrics.items():
    plt.figure()
    for n in SIZES:
        plt.plot(THREADS, [f(n, t) for t in THREADS], "o-", label=f"N = {n}")
    if name == "time":
        plt.yscale("log")
    plt.xscale("log", base=2)
    plt.xticks(THREADS, THREADS)
    plt.xlabel("Threads")
    plt.ylabel(label)
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{name}.png", dpi=120, bbox_inches="tight")
