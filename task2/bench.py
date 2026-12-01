# Usage: python bench.py  -> time.png, speedup.png, efficiency.png
import os
import subprocess
import sys

import matplotlib.pyplot as plt

SIZES = [10**5, 10**6, 10**7]
THREADS = [1, 2, 4, 8, 16, 32]
RUNS = 3  # best of RUNS

subprocess.run(["g++", "-O2", "-fopenmp", "-o", "hull", "hull.cpp"], check=True)
os.makedirs("data", exist_ok=True)

times = {}
for n in SIZES:
    path = f"data/in_{n}.txt"
    if not os.path.exists(path):
        with open(path, "w") as f:
            subprocess.run([sys.executable, "gen.py", str(n)], stdout=f, check=True)
    for t in THREADS:
        env = {**os.environ, "OMP_NUM_THREADS": str(t)}
        runs = []
        for _ in range(RUNS):
            with open(path) as f:
                r = subprocess.run(["./hull"], stdin=f, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, env=env, text=True, check=True)
            runs.append(float(r.stderr))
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
        plt.plot(THREADS, [f(n, t) for t in THREADS], "o-", label=f"N = {n:.0e}")
    if name == "time":
        plt.yscale("log")
    plt.xscale("log", base=2)
    plt.xticks(THREADS, THREADS)
    plt.xlabel("Threads")
    plt.ylabel(label)
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{name}.png", dpi=120, bbox_inches="tight")
