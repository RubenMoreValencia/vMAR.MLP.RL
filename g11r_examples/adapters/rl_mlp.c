#include "g11r/rl_mlp.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

g11r_rl_status g11r_rl_mlp_step(
    vmar_mlp_model *online_model, const vmar_mlp_model *target_model,
    const g11r_rl_transition *transitions, size_t samples,
    const unsigned char *next_allowed, double gamma,
    vmar_integrator integrator, double time, double step, double eta) {
    if (!online_model || !target_model || online_model == target_model ||
        !transitions || samples == 0 ||
        !isfinite(gamma) || gamma < 0 || gamma > 1 ||
        !isfinite(time) || !isfinite(step) || step <= 0 ||
        !isfinite(eta) || eta <= 0 ||
        (integrator != VMAR_EULER && integrator != VMAR_RK4))
        return G11R_RL_INVALID;
    const size_t input_width = vmar_mlp_input_width(online_model);
    const size_t action_count = vmar_mlp_output_width(online_model);
    if (!input_width || !action_count ||
        input_width != vmar_mlp_input_width(target_model) ||
        action_count != vmar_mlp_output_width(target_model) ||
        samples > SIZE_MAX / input_width || samples > SIZE_MAX / action_count ||
        samples * input_width > SIZE_MAX / sizeof(double) ||
        samples * action_count > SIZE_MAX / sizeof(double)) return G11R_RL_INVALID;
    double *x = malloc(samples * input_width * sizeof(double));
    double *q = malloc(samples * action_count * sizeof(double));
    double *next_q = calloc(samples * action_count, sizeof(double));
    double *targets = malloc(samples * sizeof(double));
    double *full = malloc(samples * action_count * sizeof(double));
    if (!x || !q || !next_q || !targets || !full) {
        free(x); free(q); free(next_q); free(targets); free(full);
        return G11R_RL_INVALID;
    }
    int valid = 1;
    for (size_t i = 0; i < samples && valid; ++i) {
        const g11r_rl_transition *t = &transitions[i];
        if (!t->observation || (!t->terminated && !t->next_observation)) {
            valid = 0; break;
        }
        for (size_t j = 0; j < input_width; ++j) {
            const double v = t->observation[j];
            if (!isfinite(v) || (!t->terminated && !isfinite(t->next_observation[j]))) {
                valid = 0; break;
            }
            x[i * input_width + j] = v;
        }
        if (valid && vmar_mlp_predict(online_model,
                                      t->observation, q + i * action_count) != VMAR_OK)
            valid = 0;
        if (valid && !t->terminated &&
            vmar_mlp_predict(target_model, t->next_observation,
                             next_q + i * action_count) != VMAR_OK)
            valid = 0;
    }
    if (valid && g11r_rl_bellman_targets(transitions, samples, next_q,
                         action_count, next_allowed, gamma, targets) != G11R_RL_OK)
        valid = 0;
    if (valid && g11r_rl_mlp_targets(transitions, samples, q,
                         action_count, targets, full) != G11R_RL_OK)
        valid = 0;
    if (valid && vmar_mlp_step(online_model, x, full, samples, integrator,
                                time, step, eta) != VMAR_OK) valid = 0;
    free(x); free(q); free(next_q); free(targets); free(full);
    return valid ? G11R_RL_OK : G11R_RL_INVALID;
}

g11r_rl_status g11r_rl_sync_target(vmar_mlp_model *target,
                                   const vmar_mlp_model *online) {
    if (!target || !online || target == online ||
        vmar_mlp_input_width(target) != vmar_mlp_input_width(online) ||
        vmar_mlp_output_width(target) != vmar_mlp_output_width(online) ||
        vmar_mlp_parameter_count(target) != vmar_mlp_parameter_count(online))
        return G11R_RL_INVALID;
    const size_t n = vmar_mlp_parameter_count(online);
    const double *p = vmar_mlp_parameters((vmar_mlp_model *)online);
    double *q = vmar_mlp_parameters(target);
    for (size_t i = 0; i < n; ++i) if (!isfinite(p[i])) return G11R_RL_INVALID;
    memcpy(q, p, n * sizeof(double));
    return G11R_RL_OK;
}

g11r_rl_status g11r_rl_train_epoch(
    vmar_mlp_model *online, const vmar_mlp_model *frozen_target,
    const g11r_rl_replay *replay, double gamma,
    vmar_integrator integrator, double time, double step, double eta,
    size_t epoch, g11r_rl_learning_trace *trace) {
    if (!online || !frozen_target || !replay || !trace || !replay->count ||
        replay->observation_width != vmar_mlp_input_width(online) ||
        vmar_mlp_output_width(online) != vmar_mlp_output_width(frozen_target))
        return G11R_RL_INVALID;
    const size_t actions = vmar_mlp_output_width(online);
    double *next_q = malloc(actions * sizeof(double));
    double *current_q = malloc(actions * sizeof(double));
    if (!next_q || !current_q) { free(next_q); free(current_q); return G11R_RL_INVALID; }
    double squared = 0;
    int valid = 1;
    for (size_t i = 0; i < replay->count && valid; ++i) {
        const g11r_rl_transition *t = &replay->transitions[i];
        if (!t->observation || t->action >= actions ||
            vmar_mlp_predict(online, t->observation, current_q) != VMAR_OK) {
            valid = 0; break;
        }
        double target_value = t->reward;
        if (!t->terminated) {
            if (!t->next_observation ||
                vmar_mlp_predict(frozen_target, t->next_observation, next_q) != VMAR_OK) {
                valid = 0; break;
            }
            double highest = -INFINITY;
            for (size_t a = 0; a < actions; ++a) {
                if (!isfinite(next_q[a])) { valid = 0; break; }
                if (next_q[a] > highest) highest = next_q[a];
            }
            target_value += gamma * highest;
        }
        double error = current_q[t->action] - target_value;
        if (!isfinite(error)) valid = 0;
        squared += error * error;
    }
    free(next_q); free(current_q);
    if (!valid || !isfinite(squared)) return G11R_RL_INVALID;
    const double rmse = sqrt(squared / replay->count);
    if (g11r_rl_mlp_step(online, frozen_target, replay->transitions,
                          replay->count, NULL, gamma, integrator, time, step, eta))
        return G11R_RL_INVALID;
    double norm = 0;
    const size_t n = vmar_mlp_parameter_count(online);
    const double *p = vmar_mlp_parameters(online);
    for (size_t i = 0; i < n; ++i) norm += p[i] * p[i];
    if (!isfinite(norm)) return G11R_RL_INVALID;
    *trace = (g11r_rl_learning_trace){epoch, replay->count, time + step,
        rmse, rmse * rmse / actions, sqrt(norm), 0};
    return G11R_RL_OK;
}
