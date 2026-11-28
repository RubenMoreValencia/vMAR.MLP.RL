#include "g11r/rl.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *file = fopen(argv[1], "r");
    if (!file) return 2;
    char row[256];
    if (!fgets(row, sizeof(row), file)) { fclose(file); return 2; }
    const double x[] = {0, 1};
    const g11r_rl_transition t[] = {
        {x, 0, 1, x + 1, 0, 0},
        {x, 1, 2, NULL, 1, 0},
        {x + 1, 1, -1, x, 0, 1},
        {x + 1, 0, 5, x, 0, 0}
    };
    const double next_q[] = {3, 9, 0, 0, -2, 4, -7, 5};
    const unsigned char mask[] = {1, 0, 1, 1, 1, 1, 1, 1};
    const double current[] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    double y[4], full[8];
    if (g11r_rl_bellman_targets(t, 4, next_q, 2, mask, 0.5, y) ||
        g11r_rl_mlp_targets(t, 4, current, 2, y, full)) { fclose(file); return 1; }
    size_t count = 0;
    while (fgets(row, sizeof(row), file)) {
        char kind[32]; unsigned index; double expected;
        if (sscanf(row, "%31[^,],%u,%lf", kind, &index, &expected) != 3) {
            fclose(file); return 1;
        }
        const int bellman = strcmp(kind, "bellman") == 0;
        if ((!bellman && strcmp(kind, "mlp") != 0) || index == 0 ||
            index > (bellman ? 4u : 8u) ||
            fabs((bellman ? y[index - 1] : full[index - 1]) - expected) > 1e-12) {
            fclose(file); return 1;
        }
        count++;
    }
    fclose(file);
    if (count != 12) return 1;
    puts("G1.1-RL R-C23 independent Bellman/MLP parity: 12 coordinates, 0 failures");
    return 0;
}
