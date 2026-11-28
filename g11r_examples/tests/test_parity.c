#include "g11r/simulation.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("R fixture"); return 2; }
    char line[512];
    if (!fgets(line, sizeof(line), f)) { fclose(f); return 2; }
    unsigned rows = 0;
    int failures = 0;
    while (fgets(line, sizeof(line), f)) {
        char scenario[80], policy[80];
        unsigned steps, terminal;
        double total_reward, state0;
        if (sscanf(line, "%79[^,],%79[^,],%u,%lf,%u,%lf",
                   scenario, policy, &steps, &total_reward, &terminal, &state0) != 6) {
            failures++;
            continue;
        }
        int selected = -1;
        for (unsigned i = 0; i < G11R_SCENARIO_COUNT; i++)
            if (strcmp(scenario, g11r_name((g11r_scenario)i)) == 0) selected = (int)i;
        g11r_policy p = NULL;
        if (strcmp(policy, "fixed") == 0) p = g11r_fixed_policy;
        if (strcmp(policy, "one_step_reference") == 0) p = g11r_reference_policy;
        g11r_result result;
        if (selected < 0 || !p ||
            !g11r_simulate((g11r_scenario)selected, p, NULL, 12, &result)) {
            failures++;
            continue;
        }
        if (result.steps != steps || result.terminal != terminal ||
            fabs(result.total_reward - total_reward) > 1e-9 ||
            fabs(result.final_state.state[0] - state0) > 1e-9) failures++;
        rows++;
    }
    fclose(f);
    printf("G1.1-R independent scenario R-C23 parity: %u rows, %d failures\n", rows, failures);
    return rows == 10 && failures == 0 ? 0 : 1;
}
