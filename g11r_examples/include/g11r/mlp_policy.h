#ifndef G11R_MLP_POLICY_H
#define G11R_MLP_POLICY_H

#include "g11r/simulation.h"
#include "vmar_mlp/mlp.h"

/* Model must have exactly 4 inputs and 3 output action scores.
 * The fourth coordinate is periodic phenomenon time, not learning time.
 * Trained weights and their scientific justification are caller-owned. */
typedef struct {
    const vmar_mlp_model *model;
} g11r_mlp_context;

int g11r_mlp_policy(g11r_scenario scenario, const g11r_state *state,
                    void *context);
void g11r_features(const g11r_state *state, double out[4]);

#endif
