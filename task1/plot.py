#!/usr/bin/env python3
"""Plotting for Lab 2 Task 1: Monte Carlo π estimation.
Append to benchmark.py or run standalone after benchmark.csv exists."""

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
POINTS  = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000]


def load_csv():
    rows = []
    with CSV_PATH.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "threads": int(r["threads"]),
                "points":  int(r["points"]),
                "seconds": float(r["seconds"]),
            })
    return rows


def mean_time(rows, threads, points):
    vals = [r["seconds"] for r in rows
            if r["threads"] == threads and r["points"] == points]
    return sum(vals) / len(vals) if vals else float("nan")


def save(fig, name):
    PLOTS_DIR.mkdir(exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def plot_time(rows):
    fig, ax = plt.subplots(figsize=(9, 5))
    for pts in POINTS:
        ys = [mean_time(rows, t, pts) for t in THREADS]
        ax.plot(THREADS, ys, "o-", label=f"{pts:,}")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("Task 1 — Mean time")
    ax.legend(title="Points", fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "time.png")


def plot_speedup(rows):
    fig, ax = plt.subplots(figsize=(9, 5))
    for pts in POINTS:
        t1 = mean_time(rows, 1, pts)
        ys = [t1 / mean_time(rows, t, pts) for t in THREADS]
        ax.plot(THREADS, ys, "o-", label=f"{pts:,}")
    ax.plot(THREADS, THREADS, "k--", alpha=0.3, label="Ideal")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Speedup")
    ax.set_title("Task 1 — Speedup vs 1 thread")
    ax.legend(title="Points", fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "speedup.png")


def plot_efficiency(rows):
    fig, ax = plt.subplots(figsize=(9, 5))
    for pts in POINTS:
        t1 = mean_time(rows, 1, pts)
        ys = [(t1 / mean_time(rows, t, pts)) / t * 100 for t in THREADS]
        ax.plot(THREADS, ys, "o-", label=f"{pts:,}")
    ax.axhline(100, color="k", linestyle="--", alpha=0.3)
    ax.set_xlabel("Threads")
    ax.set_ylabel("Efficiency (%)")
    ax.set_title("Task 1 — Efficiency (speedup / nthreads)")
    ax.legend(title="Points", fontsize=8)
    ax.grid(True, alpha=0.3)
    save(fig, "efficiency.png")


def main():
    if not CSV_PATH.exists():
        print(f"Error: {CSV_PATH} not found. Run benchmark.py first.", file=sys.stderr)
        sys.exit(1)
    rows = load_csv()
    print("Plotting task1...")
    plot_time(rows)
    plot_speedup(rows)
    plot_efficiency(rows)
    print("Done.")


if __name__ == "__main__":
    main()