# Lab 2, Task 4: European option pricing via Monte Carlo

Comparison of pseudo-random (MCG59) and quasi-random (R2 / bitwise Sobol)
generators for European call option pricing, parallelized with OpenMP.

## Build and run

```bash
cmake -B build && cmake --build build
./build/program nthreads npoints generator S0 K r sigma T
```

Example:
```bash
./build/program 8 5000000 sobol 100 100 0.05 0.2 1.0
```

## Problem

Price a **European call option**: the buyer gets the right to buy a stock
at strike price $K$ on maturity date $T$. The payoff is
$\max(S_T - K, 0)$. The fair price $C$ today is the expected discounted payoff:

$$C = e^{-rT} \cdot \mathbb{E}\!\left[ \max(S_T - K, 0) \right]$$

Under the Black-Scholes model, the stock follows geometric Brownian motion:

$$S_T = S_0 \cdot \exp\!\left( \left(r - \frac{\sigma^2}{2}\right) \cdot T + \sigma \cdot \sqrt{T} \cdot Z \right)$$

where $Z \sim \mathcal{N}(0,1)$. The analytical solution (used as ground truth) is:

$$C = S_0 \cdot \Phi(d_1) - K \cdot e^{-rT} \cdot \Phi(d_2)$$

$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2) \cdot T}{\sigma \cdot \sqrt{T}}, \quad
d_2 = d_1 - \sigma \cdot \sqrt{T}$$

The Monte Carlo approach approximates the expectation by averaging $N$ simulated payoffs:

$$\hat{C} = e^{-rT} \cdot \frac{1}{N} \cdot \sum_{i=1}^{N} \max\!\left( S_0 \cdot \exp\!\left(\left(r - \frac{\sigma^2}{2}\right) \cdot T + \sigma \cdot \sqrt{T} \cdot Z_i\right) - K,\; 0 \right)$$

## Solution

### Three generators

We need independent $\mathcal{N}(0,1)$ draws. All three produce uniforms $u_1, u_2 \in (0,1)$,
then use the **Box-Muller** transform:

$$z = \sqrt{-2 \cdot \ln u_1} \cdot \cos(2\pi \cdot u_2)$$

| Generator | Type | State | Convergence | Per-point cost |
|-----------|------|-------|-------------|---------------|
| **MCG59** | Pseudo-random (LCG) | Private `uint64_t` per thread | $O(1/\sqrt{N})$ | 1 mul + mask (~1 ns) |
| **R2 (Kronecker)** | Quasi-random | None — pure $f(i)$ | $\sim O(1/N)$ | 1 mul + `fmod` (~1 ns) |
| **Sobol** | Quasi-random | None — pure $f(i)$ | $\sim O(1/N)$ | ~16 XORs per call (~39 ns) |

### OpenMP parallelization

```c
#pragma omp parallel
{
    uint64_t mcg_state = 1 + tid * (1ULL << 54);  // MCG59 skip-ahead seed
    double local_sum = 0.0;    // private accumulator

    #pragma omp for nowait
    for (size_t i = 0; i < N; i++) {
        double u1, u2 = generator(i);  // MCG59 uses mcg_state; R2/Sobol use i
        double Z  = box_muller(u1, u2);
        local_sum += max(S0 * exp(drift + sigma*sqrtT * Z) - K, 0);
    }

    #pragma omp atomic
    total_sum += local_sum;     // one atomic per thread, not per iteration
}
```

**Key choices:**

- **Private accumulators** — each thread sums locally; only one atomic at the end.
- **Static scheduling** — thread $k$ gets iterations $[k \cdot N/T,\; (k+1) \cdot N/T)$.
- **No arrays** — points consumed immediately; memory $O(1)$.
- R2 and Sobol are **stateless** pure functions of $i$ — any thread can compute
  any point independently. MCG59 uses per-thread private state with skip-ahead
  seeding to decorrelate streams.

| Aspect | MCG59 | R2 | Sobol |
|--------|-------|----|-------|
| Per-thread state | Private `uint64_t` | None | None |
| Same result across thread counts? | No | Yes | Yes |
| Critical sections | None | None | None |

## Benchmarks

**Hardware:** AMD Ryzen 7 9800X3D (8 cores, 16 logical processors), WSL2
**Compiler:** GCC 13.3.0, `-O2 -fopenmp`
**Test parameters:** $S_0 = 100$, $K = 100$, $r = 0.05$, $\sigma = 0.2$, $T = 1.0$ (at-the-money)
**Analytical (BS) price:** 10.45058357
**Date:** 2 December 2026

Methodology: 1 warm-up + 5 measured runs per configuration.

### Runtime vs threads

![Time at N=100K](plots/time_N100000.png)

At 100K points, all three generators run in under 5 ms — thread overhead
dominates at small workloads and speedup is marginal.

![Time at N=1M](plots/time_N1000000.png)

At 1M points, Sobol's heavier per-point computation becomes visible
(~4× slower than MCG59/R2), but all generators scale with threads.

![Time at N=5M](plots/time_N5000000.png)

At 5M points, the workload is large enough for clear scaling. Sobol
on 1 thread takes 0.45 s vs MCG59 at 0.12 s — but Sobol achieves
far better accuracy for the same N (see below).

### Speedup at 5M points

![Speedup at 5M](plots/speedup.png)

| Generator | 8-thread speedup |
|-----------|:---:|
| MCG59 | $5.20\times$ |
| R2 | $4.93\times$ |
| Sobol | **$6.26\times$** |

Sobol scales best because its heavier per-point workload ($\sim$16 XORs
vs 1 multiplication) gives the OpenMP scheduler more work to amortize
thread overhead.

### Accuracy convergence

![Error vs N](plots/error_vs_N.png)

Reference lines show $O(1/\sqrt{N})$ (pseudo-random) and $O(1/N)$
(quasi-random) convergence rates.

**Key observations:**

- **Sobol is consistently the most accurate.** At $N=100\text{K}$, Sobol
  achieves $1.2 \cdot 10^{-3}$ error — already better than MCG59 at
  $N=5\text{M}$ ($7.9 \cdot 10^{-3}$). At $N=5\text{M}$, Sobol gives
  $2.8 \cdot 10^{-5}$ — three correct decimal digits.
- **MCG59 fluctuates** — the error at 100K (0.062) is worse than at 10K
  (0.032), a typical pseudo-random artifact.
- **R2 converges better than MCG59** but slower than Sobol. At 5M it
  reaches $9.0 \cdot 10^{-4}$, roughly $30\times$ worse than Sobol at
  the same N.

### Time-accuracy tradeoff

![Tradeoff](plots/tradeoff.png)

Lower-left is better (less time, less error). Sobol dominates: it
achieves error $\approx 10^{-5}$ in 0.07 s on 8 threads, while MCG59
needs $\approx$0.02 s just to reach $10^{-2}$ error.

## Conclusions

- **Sobol dominates in accuracy.** The GF(2)-correct recurrence
  (see `.CLARIFY.md`) produces proper low-discrepancy samples that
  converge at $\sim O(1/N)$ vs $O(1/\sqrt{N})$ for pseudo-random.
  At $N=5\text{M}$, Sobol's error ($2.8 \cdot 10^{-5}$) is
  $\sim 280\times$ better than MCG59 at the same N.

- **The cost is generator speed.** Our bit-loop Sobol spends $\sim$81%
  of runtime on uniform generation vs $\sim$12% for MCG59/R2.
  An incremental variant using `__builtin_ctzll` would replace the
  per-point loop with a single XOR, matching R2 speed.

- **All three scale well with OpenMP.** Speedups of $4.9\text{--}6.3\times$
  on 8 threads at 5M points. Sobol achieves the best speedup because
  heavier per-point work better amortizes thread overhead.

- **Stateless generators simplify parallel code.** R2 and Sobol are
  pure functions of $i$ — no shared state, reproducible across thread
  counts. MCG59 uses per-thread state with skip-ahead seeds to
  decorrelate per-thread streams.

Raw data: [`benchmark.csv`](benchmark.csv). Plotting: [`python plot.py`](plot.py).
More detail: [.CLARIFY.md](.CLARIFY.md).