/* Optional distance-only kernel. Arrays are owned by NumPy, rows have 9 features.
   Keep the same band, predecessor order and normalization as dtw._solve. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
__declspec(dllexport)
#endif
int match_v1(const double *query, int m, const double *refs, const int64_t *sizes,
             int count, const double *weights, double *result) {
    typedef struct { double cost; int length; } Cell;
    int max_n = 0;
    for (int k = 0; k < count; ++k)
        if (sizes[k] > max_n) max_n = (int)sizes[k];
    Cell *work = malloc(2 * ((size_t)max_n + 1) * sizeof(Cell));
    if (!work) return 0;
    for (int k = 0; k < count; ++k) {
        int n = (int)sizes[k];
        double band = fmax(.20, 1.0 / (m < n ? m : n));
        Cell *prev = work, *row = work + max_n + 1;
        prev[0] = (Cell){0., 0};
        int first = 0, last = 0;
        for (int i = 1; i <= m; ++i) {
            double p = (double)i / m;
            int lo = (int)fmax(1., ceil((p - band - 1e-12) * n));
            int hi = (int)fmin(n, floor((p + band + 1e-12) * n));
            const double *x = query + 9 * (i - 1);
            for (int j = lo; j <= hi; ++j) {
                Cell best = {INFINITY, 0};
                if (j - 1 >= first && j - 1 <= last) best = prev[j-1];
                if (j >= first && j <= last && prev[j].cost + .02 < best.cost)
                    best = (Cell){prev[j].cost + .02, prev[j].length};
                if (j > lo && row[j-1].cost + .02 < best.cost)
                    best = (Cell){row[j-1].cost + .02, row[j-1].length};
                double d = 0.;
                for (int a = 0; a < 9; ++a) {
                    double v = x[a] - refs[9*j + a];
                    d += v*v * weights[a];
                }
                row[j] = (Cell){best.cost + sqrt(d), best.length + 1};
            }
            Cell *swap = prev; prev = row; row = swap;
            first = lo; last = hi;
        }
        result[k] = prev[n].cost / prev[n].length;
        refs += 9 * (n + 1);
    }
    free(work);
    return 1;
}
