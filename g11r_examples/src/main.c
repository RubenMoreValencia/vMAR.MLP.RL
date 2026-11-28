#include "g11r/simulation.h"
#include <stdio.h>

int main(void) {
    puts("scenario,policy,steps,total_reward,terminal,final_state0");
    for (unsigned s = 0; s < G11R_SCENARIO_COUNT; s++) {
        g11r_policy policies[] = {g11r_fixed_policy, g11r_reference_policy};
        const char *names[] = {"fixed", "one_step_reference"};
        for (unsigned p = 0; p < 2; p++) {
            g11r_result result;
            if (!g11r_simulate((g11r_scenario)s, policies[p], NULL, 12, &result)) return 1;
            printf("%s,%s,%u,%.12f,%u,%.12f\n", g11r_name((g11r_scenario)s),
                   names[p], result.steps, result.total_reward,
                   result.terminal, result.final_state.state[0]);
        }
    }
    return 0;
}
