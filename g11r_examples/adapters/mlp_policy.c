#include "g11r/mlp_policy.h"
#include <math.h>

void g11r_features(const g11r_state *state, double out[4]) {
    for (unsigned j = 0; j < 3; ++j) out[j] = state->state[j] / 12.;
    out[3] = (double)(state->time % 12) / 12.;
}

int g11r_mlp_policy(g11r_scenario scenario, const g11r_state *state,
                    void *context) {
    g11r_mlp_context *ctx = context;
    if (!state || !ctx || !ctx->model ||
        vmar_mlp_input_width(ctx->model) != 4 ||
        vmar_mlp_output_width(ctx->model) != g11r_action_count(scenario))
        return -1;
    double scores[3];
    double features[4];
    g11r_features(state, features);
    if (vmar_mlp_predict(ctx->model, features, scores) != VMAR_OK)
        return -1;
    int selected = -1;
    double best = -INFINITY;
    for (unsigned a = 0; a < 3; a++) {
        if (!isfinite(scores[a])) return -1;
        if (selected < 0 || scores[a] > best) { selected = (int)a; best = scores[a]; }
    }
    return selected;
}
