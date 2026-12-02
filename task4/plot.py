#!/usr/bin/env python3
"""Plotting for Lab 2 Task 4: European option pricing.
Run standalone after benchmark.csv exists."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
CSV_PATH = PROJECT_DIR / "benchmark.csv"
PLOTS_DIR = PROJECT_DIR / "plots"

THREADS = [1, 2, 4, 8]
POINTS  = [10_000, 100_000, 500_000, 1_000_000, 5_000_000]
GENS    = ["mcg59", "r2", "sobol"]


def load_csv():
    rows = []
    with CSV_PATH.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "generator": r["generator"],
                "threads":   int(r["threads"]),
                "points":    int(r["points"]),
                "seconds":   float(r["seconds"]),
                "abs_error": float(r["abs_error"]) if r.get("abs_error") else None,
            })
    return rows


def mean_time(rows, gen, threads, points):
    vals = [r["seconds"] for r in rows
            if r["generator"] == gen and r["threads"] == threads
            and r["points"] == points]
    return sum(vals) / len(vals) if vals else float("nan")


def mean_error(rows, gen, threads, points):
    vals = [r["abs_error"] for r in rows
            if r["generator"] == gen and r["threads"] == threads
            and r["points"] == points and r["abs_error"] is not None]
    return sum(vals) / len(vals) if vals else None


def save(fig, name):
    PLOTS_DIR.mkdir(exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def plot_time(rows):
    """Time per generator at key N values."""
    for pts in [100_000, 1_000_000, 5_000_000]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for g in GENS:
            ys = [mean_time(rows, g, t, pts) for t in THREADS]
            ax.plot(THREADS, ys, "o-", label=g)
        ax.set_xlabel("Threads")
        ax.set_ylabel("Wall time (s)")
        ax.set_title(f"Task 4 — Time (N={pts:,})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        save(fig, f"time_N{pts}.png")


def plot_speedup(rows):
    """Speedup at 5M points."""
    pts = 5_000_000
    fig, ax = plt.subplots(figsize=(9, 5))
    for g in GENS:
        t1 = mean_time(rows, g, 1, pts)
        ys = [t1 / mean_time(rows, g, t, pts) for t in THREADS]
        ax.plot(THREADS, ys, "o-", label=g)
    ax.plot(THREADS, THREADS, "k--", alpha=0.3, label="Ideal")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Speedup")
    ax.set_title(f"Task 4 — Speedup (N={pts:,})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "speedup.png")


def plot_error_vs_n(rows):
    """Error convergence: single-thread, all generators."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for g in GENS:
        xs, ys = [], []
        for pts in POINTS:
            e = mean_error(rows, g, 1, pts)
            if e is not None:
                xs.append(pts)
                ys.append(e)
        ax.loglog(xs, ys, "o-", label=g)

    # O(1/sqrt(N)) and O(1/N) reference lines
    ref_n = POINTS
    ax.loglog(ref_n, [1 / n**0.5 for n in ref_n], "k:", alpha=0.3,
             label=r"$O(1/\sqrt{N})$")
    ax.loglog(ref_n, [1 / n for n in ref_n], "k-.", alpha=0.3,
             label=r"$O(1/N)$")

    ax.set_xlabel("N (points)")
    ax.set_ylabel("Absolute error")
    ax.set_title("Task 4 — Accuracy convergence (1 thread)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "error_vs_N.png")


def plot_tradeoff(rows):
    """Time-accuracy tradeoff on 8 threads."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for g in GENS:
        xs, ys = [], []
        for pts in POINTS:
            t = mean_time(rows, g, 8, pts)
            e = mean_error(rows, g, 8, pts)
            if t and e is not None:
                xs.append(t)
                ys.append(e)
        ax.loglog(xs, ys, "o-", label=g)
    ax.set_xlabel("Time on 8 threads (s)")
    ax.set_ylabel("Absolute error")
    ax.set_title("Task 4 — Time-accuracy tradeoff (8 threads)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "tradeoff.png")


def main():
    if not CSV_PATH.exists():
        print(f"Error: {CSV_PATH} not found. Run benchmark.py first.", file=sys.stderr)
        sys.exit(1)
    rows = load_csv()
    print("Plotting task4...")
    plot_time(rows)
    plot_speedup(rows)
    plot_error_vs_n(rows)
    plot_tradeoff(rows)
    print("Done.")


if __name__ == "__main__":
    main()