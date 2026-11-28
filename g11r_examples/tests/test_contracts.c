#include "g11r/simulation.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static int invalid_policy(g11r_scenario s, const g11r_state *x, void *ctx) {
    (void)s; (void)x; (void)ctx;
    return 99;
}

int main(void) {
    for (unsigned i = 0; i < G11R_SCENARIO_COUNT; i++) {
        g11r_scenario s = (g11r_scenario)i;
        g11r_state initial = g11r_initial(s);
        assert(g11r_action_count(s) == 3);
        g11r_transition trans;
        assert(!g11r_step(s, &initial, 3, &trans));
        for (unsigned a = 0; a < 3; a++) {
            assert(g11r_step(s, &initial, a, &trans));
            assert(isfinite(trans.reward));
            assert(trans.next.time == 1);
            for (unsigned j = 0; j < 3; j++) assert(isfinite(trans.next.state[j]));
        }
        g11r_result a, b, c;
        assert(g11r_simulate(s, g11r_fixed_policy, NULL, 12, &a));
        assert(g11r_simulate(s, g11r_fixed_policy, NULL, 12, &b));
        assert(g11r_simulate(s, g11r_reference_policy, NULL, 12, &c));
        assert(a.total_reward == b.total_reward);
        assert(a.steps == b.steps);
        assert(a.steps <= 12 && c.steps <= 12);
        assert(!g11r_simulate(s, invalid_policy, NULL, 12, &c));
        assert(c.invalid_actions == 1);
    }
    puts("G1.1-R five example contracts: PASS");
    return 0;
}
