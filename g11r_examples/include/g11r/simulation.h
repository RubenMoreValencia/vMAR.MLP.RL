#ifndef G11R_SIMULATION_H
#define G11R_SIMULATION_H

#include <stddef.h>

/* Consumer-only examples. The public vMAR.MLP ABI is unchanged. */
typedef enum {
    G11R_EXPLORER,
    G11R_RESERVOIR,
    G11R_REGIME,
    G11R_FACTORY,
    G11R_RESCUE,
    G11R_SCENARIO_COUNT
} g11r_scenario;

typedef struct {
    double state[3];
    unsigned time;
} g11r_state;

typedef struct {
    g11r_state next;
    double reward;
    int terminal;
} g11r_transition;

/* Scores can come from vmar_mlp_predict or a fixed reference model.
 * The caller owns the model context and decides whether/how to train it. */
typedef int (*g11r_policy)(g11r_scenario scenario, const g11r_state *state,
                           void *context);

typedef struct {
    double total_reward;
    unsigned steps;
    unsigned invalid_actions;
    unsigned terminal;
    g11r_state final_state;
} g11r_result;

const char *g11r_name(g11r_scenario scenario);
unsigned g11r_action_count(g11r_scenario scenario);
g11r_state g11r_initial(g11r_scenario scenario);
int g11r_step(g11r_scenario scenario, const g11r_state *state,
              unsigned action, g11r_transition *transition);
int g11r_simulate(g11r_scenario scenario, g11r_policy policy, void *context,
                  unsigned horizon, g11r_result *result);
int g11r_fixed_policy(g11r_scenario scenario, const g11r_state *state,
                      void *context);
int g11r_reference_policy(g11r_scenario scenario, const g11r_state *state,
                          void *context);

#endif
