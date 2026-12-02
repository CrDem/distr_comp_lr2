// Dirichlet problem for the Poisson equation on the unit square:
// Gauss–Seidel with a block wavefront, parallelized with OpenMP.
// Usage: OMP_NUM_THREADS=k ./dirichlet N eps max_iter  ->  "iterations time max_error"
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;

const int B = 64;  // block size

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    int n = atoi(argv[1]), maxIter = atoi(argv[3]);
    double eps = atof(argv[2]), h = 1.0 / (n + 1), c = 1.0;
    int m = n + 2, nb = (n + B - 1) / B;

    // Test: f = -2π² sin(πx) sin(πy), u = c on the border; exact u = c + sin(πx) sin(πy)
    vector<double> u(m * m, c), f(m * m);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
            f[i * m + j] = -2 * M_PI * M_PI * sin(M_PI * i * h) * sin(M_PI * j * h);

    double t = omp_get_wtime(), dmax;
    int it = 0;
    do {
        dmax = 0;
        for (int k = 0; k < 2 * nb - 1; k++) {  // wave: blocks with bi + bj = k
#pragma omp parallel for reduction(max : dmax)
            for (int bi = max(0, k - nb + 1); bi <= min(k, nb - 1); bi++) {
                int bj = k - bi;
                for (int i = bi * B + 1; i <= min(n, (bi + 1) * B); i++)
                    for (int j = bj * B + 1; j <= min(n, (bj + 1) * B); j++) {
                        double* p = &u[i * m + j];
                        double v = 0.25 * (p[-m] + p[m] + p[-1] + p[1] - h * h * f[i * m + j]);
                        dmax = max(dmax, fabs(v - *p));
                        *p = v;
                    }
            }
        }
    } while (++it < maxIter && dmax >= eps);
    t = omp_get_wtime() - t;

    double err = 0;
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= n; j++)
            err = max(err, fabs(u[i * m + j] - c - sin(M_PI * i * h) * sin(M_PI * j * h)));
    printf("%d %.6f %.6e\n", it, t, err);
}
