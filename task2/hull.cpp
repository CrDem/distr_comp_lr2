// Preparata–Hong convex hull, parallelized with OpenMP tasks.
// Usage: OMP_NUM_THREADS=k ./hull < in.txt > out.txt   (compute time -> stderr)
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <vector>
using namespace std;

struct P { double x, y; };
using Hull = vector<P>;  // vertices in CCW order

const int CUTOFF = 1 << 14;  // smaller subproblems are solved without new tasks

double cross(const P& o, const P& a, const P& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}
bool lessX(const P& a, const P& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); }

// Merge hulls L and R (L entirely left of R) via upper and lower common tangents.
Hull merge(const Hull& L, const Hull& R) {
    int n = L.size(), m = R.size();
    auto nx = [](int i, int k) { return (i + 1) % k; };
    auto pv = [](int i, int k) { return (i + k - 1) % k; };
    int l0 = max_element(L.begin(), L.end(), lessX) - L.begin();
    int r0 = min_element(R.begin(), R.end(), lessX) - R.begin();

    int lt = l0, rt = r0;  // upper tangent: move while a neighbour is above the line
    for (bool moved = true; moved;) {
        moved = false;
        while (cross(L[lt], R[rt], R[pv(rt, m)]) > 0) rt = pv(rt, m), moved = true;
        while (cross(L[lt], R[rt], L[nx(lt, n)]) > 0) lt = nx(lt, n), moved = true;
    }
    int lb = l0, rb = r0;  // lower tangent: move while a neighbour is below the line
    for (bool moved = true; moved;) {
        moved = false;
        while (cross(L[lb], R[rb], R[nx(rb, m)]) < 0) rb = nx(rb, m), moved = true;
        while (cross(L[lb], R[rb], L[pv(lb, n)]) < 0) lb = pv(lb, n), moved = true;
    }

    Hull H;  // R from rb to rt, then L from lt to lb (both CCW)
    for (int k = rb;; k = nx(k, m)) { H.push_back(R[k]); if (k == rt) break; }
    for (int k = lt;; k = nx(k, n)) { H.push_back(L[k]); if (k == lb) break; }
    return H;
}

Hull build(P* a, int n) {
    if (n <= 2) return Hull(a, a + n);
    int h = n / 2;
    nth_element(a, a + h, a + n, lessX);  // split by median x
    Hull L, R;
#pragma omp task shared(L) if (n > CUTOFF)
    L = build(a, h);
    R = build(a + h, n - h);
#pragma omp taskwait
    return merge(L, R);
}

int main() {
    int n;
    if (scanf("%d", &n) != 1) return 1;
    vector<P> a(n);
    for (auto& p : a)
        if (scanf("%lf %lf", &p.x, &p.y) != 2) return 1;

    double t = omp_get_wtime();
    Hull H;
#pragma omp parallel
#pragma omp single
    H = build(a.data(), n);
    t = omp_get_wtime() - t;

    printf("%zu\n", H.size());
    for (auto& p : H) printf("%.15g %.15g\n", p.x, p.y);
    fprintf(stderr, "%.6f\n", t);
}
