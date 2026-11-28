#include "vmar_mlp_rl/rl.h"
#include <stdio.h>

int main(void) {
    const double x[] = {0}, nx[] = {1};
    const vmar_mlp_rl_transition t[] = {
        {x, 0, 1, nx, 0, 0},
        {x, 1, 2, NULL, 1, 0},
        {nx, 1, -1, x, 0, 1},
        {nx, 0, 5, x, 0, 0}
    };
    const double next_q[] = {3, 9, 0, 0, -2, 4, -7, 5};
    const unsigned char mask[] = {1, 0, 1, 1, 1, 1, 1, 1};
    const double q[] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    double y[4], full[8];
    if (vmar_mlp_rl_bellman_targets(t, 4, next_q, 2, mask, 0.5, y) ||
        vmar_mlp_rl_full_targets(t, 4, q, 2, y, full)) return 1;
    puts("kind,index,expected");
    for (size_t i = 0; i < 4; ++i) printf("bellman,%zu,%.17g\n", i + 1, y[i]);
    for (size_t i = 0; i < 8; ++i) printf("mlp,%zu,%.17g\n", i + 1, full[i]);
    return 0;
}
