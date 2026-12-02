# Lab 2, Task 1: Monte Carlo estimation of π

Parallel π estimation using OpenMP with a Monte Carlo method.

## Build and run

```bash
cmake -B build && cmake --build build
./build/program nthreads npoints
```

Example:
```bash
./build/program 4 5000000
```

## Problem

Estimate π by sampling random points uniformly from $[-1, 1] \times [-1, 1]$.
Points inside the unit circle $x^2 + y^2 \leq 1$ are counted:

$$\pi \approx 4 \times \frac{\text{hits}}{\text{total}}$$

The method converges as $O(1/\sqrt{n})$.

## Solution

### OpenMP parallelization

Each thread maintains a private PRNG state (`my_rand` LCG) with
skip-ahead seeding to decorrelate per-thread streams. The loop is
parallelized with `#pragma omp for reduction(+:total_hits)`. Each thread
accumulates hits in a private variable; OpenMP's reduction clause
atomically sums them at the end — only one atomic per thread,
not per iteration.

No shared state, no arrays. Memory usage: $O(1)$.

## Benchmarks

**Hardware:** AMD Ryzen 7 9800X3D (8 cores, 16 logical processors), WSL2
**Compiler:** GCC 13.3.0, `-O2 -fopenmp`
**Date:** 2 December 2026

Methodology: 1 warm-up + 5 measured runs per configuration.

### Runtime

![Mean time vs threads](plots/time.png)

At small point counts (100K) thread overhead dominates and time barely
improves. At 10M points the workload is large enough to benefit from all
8 cores.

### Speedup

![Speedup vs threads](plots/speedup.png)

The dashed line marks ideal linear speedup. At 10M points the program
achieves $5.12\times$ on 8 threads.

### Efficiency

![Efficiency vs threads](plots/efficiency.png)

Efficiency = speedup / nthreads. The 100K curve shows severe overhead
(only 13% at 8 threads). At 10M points the 8-thread efficiency reaches
64%, indicating good scaling for an embarrassingly parallel workload.

## Conclusions

- The Monte Carlo method converges as $O(1/\sqrt{n})$: each $100\times$ increase in
  points yields roughly one additional correct decimal digit.
- For small point counts (100K), thread overhead dominates — speedup is
  near $1\times$ and efficiency is poor.
- At 10M points, speedup reaches $5.12\times$ on 8 threads (64% efficiency),
  showing good scaling.
- Skip-ahead seeding eliminates correlation between per-thread LCG streams,
  giving meaningful statistical error estimates.

Raw data: [`benchmark.csv`](benchmark.csv). Plotting: [`python plot.py`](plot.py).