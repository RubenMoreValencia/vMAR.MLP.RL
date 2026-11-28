#include "g11r/rl.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static int close_enough(double a, double b) { return fabs(a - b) < 1e-12; }

int main(void) {
    const double x0[] = {0.0}, x1[] = {1.0};
    const g11r_rl_transition transitions[] = {
        {x0, 0, 1.0, x1, 0, 0},
        {x0, 1, 2.0, NULL, 1, 0},
        {x1, 1, -1.0, x0, 0, 1},
        {x1, 0, 5.0, x0, 0, 0}
    };
    const double next_q[] = {3, 9, 0, 0, -2, 4, -7, 5};
    const unsigned char mask[] = {1, 0, 1, 1, 1, 1, 1, 1};
    double y[4] = {0};
    assert(g11r_rl_bellman_targets(transitions, 4, next_q, 2, mask, 0.5, y)
           == G11R_RL_OK);
    assert(close_enough(y[0], 2.5));
    assert(close_enough(y[1], 2.0));
    assert(close_enough(y[2], 1.0)); /* truncated => bootstrap */
    assert(close_enough(y[3], 7.5));
    const double q[] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    double full[8];
    assert(g11r_rl_mlp_targets(transitions, 4, q, 2, y, full) == G11R_RL_OK);
    const double expected[] = {2.5, 0.2, 0.3, 2.0, 0.5, 1.0, 7.5, 0.8};
    for (size_t j = 0; j < 8; ++j) assert(close_enough(full[j], expected[j]));

    g11r_rl_rng rng;
    assert(g11r_rl_seed(&rng, 42) == G11R_RL_OK);
    const double scores[] = {9, 9, -1};
    const unsigned char allowed[] = {1, 1, 0};
    size_t action = 99;
    assert(g11r_rl_select_action(scores, allowed, 3, 0, &rng, &action) == G11R_RL_OK);
    assert(action == 0); /* ties choose earliest available */
    assert(g11r_rl_select_action(scores, allowed, 3, 1, &rng, &action) == G11R_RL_OK);
    assert(action < 2);
    assert(g11r_rl_seed(&rng, 0) == G11R_RL_INVALID);
    assert(g11r_rl_bellman_targets(transitions, 4, next_q, 2, mask, 1.1, y)
           == G11R_RL_INVALID);
    puts("G1.1-RL C23 contract: PASS (Bellman, terminal, truncated, masks, MLP, RNG)");
    return 0;
}
