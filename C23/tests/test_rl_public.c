#include "vmar_mlp_rl/rl.h"
#include <assert.h>
#include <math.h>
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
    const double expected[] = {2.5, 0.2, 0.3, 2, 0.5, 1, 7.5, 0.8};
    double y[4] = {0}, full[8] = {0};
    assert(vmar_mlp_rl_bellman_targets(t, 4, next_q, 2, mask, 0.5, y)
           == VMAR_MLP_RL_OK);
    assert(fabs(y[0] - 2.5) < 1e-12 && fabs(y[2] - 1) < 1e-12);
    assert(vmar_mlp_rl_full_targets(t, 4, q, 2, y, full) == VMAR_MLP_RL_OK);
    for (size_t i = 0; i < 8; ++i) assert(fabs(full[i] - expected[i]) < 1e-12);
    assert(vmar_mlp_rl_bellman_targets(t, 4, next_q, 2, mask, 1.1, y)
           == VMAR_MLP_RL_INVALID);
    vmar_mlp_rl_rng rng;
    const double tie[] = {9, 9, -1};
    const unsigned char allowed[] = {1, 1, 0};
    size_t action = 99;
    assert(vmar_mlp_rl_seed(&rng, 42) == VMAR_MLP_RL_OK);
    assert(vmar_mlp_rl_action(tie, allowed, 3, 0, &rng, &action) == VMAR_MLP_RL_OK);
    assert(action == 0);
    puts("vMAR.MLP.RL staged public C23 contracts: PASS");
    return 0;
}
