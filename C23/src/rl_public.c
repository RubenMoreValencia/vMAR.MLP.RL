#include "vmar_mlp_rl/rl.h"
#include "g11r/rl_mlp.h"
#include <stdlib.h>
#include <stdint.h>

/* ABI facade: the established experimental implementation is linked once,
 * not copied into the vMAR/vMAR.MLP mathematical core. */
static g11r_rl_transition *as_private(const vmar_mlp_rl_transition *t,
                                     size_t n) {
    if (!t || !n || n > SIZE_MAX / sizeof(g11r_rl_transition)) return NULL;
    g11r_rl_transition *p = calloc(n, sizeof(*p));
    if (!p) return NULL;
    for (size_t i = 0; i < n; ++i) {
        p[i] = (g11r_rl_transition){t[i].observation, t[i].action,
            t[i].reward, t[i].next_observation, t[i].terminated, t[i].truncated};
    }
    return p;
}

vmar_mlp_rl_status vmar_mlp_rl_bellman_targets(
    const vmar_mlp_rl_transition *transitions, size_t count,
    const double *frozen_next_q, size_t action_count,
    const unsigned char *next_allowed, double gamma, double *targets) {
    g11r_rl_transition *p = as_private(transitions, count);
    if (!p) return VMAR_MLP_RL_INVALID;
    const g11r_rl_status status = g11r_rl_bellman_targets(
        p, count, frozen_next_q, action_count, next_allowed, gamma, targets);
    free(p);
    return status == G11R_RL_OK ? VMAR_MLP_RL_OK : VMAR_MLP_RL_INVALID;
}

vmar_mlp_rl_status vmar_mlp_rl_full_targets(
    const vmar_mlp_rl_transition *transitions, size_t count,
    const double *frozen_current_q, size_t action_count,
    const double *bellman_targets, double *full_targets) {
    g11r_rl_transition *p = as_private(transitions, count);
    if (!p) return VMAR_MLP_RL_INVALID;
    const g11r_rl_status status = g11r_rl_mlp_targets(p, count,
        frozen_current_q, action_count, bellman_targets, full_targets);
    free(p);
    return status == G11R_RL_OK ? VMAR_MLP_RL_OK : VMAR_MLP_RL_INVALID;
}

vmar_mlp_rl_status vmar_mlp_rl_seed(vmar_mlp_rl_rng *rng, uint32_t seed) {
    if (!rng) return VMAR_MLP_RL_INVALID;
    g11r_rl_rng private_rng;
    if (g11r_rl_seed(&private_rng, seed) != G11R_RL_OK)
        return VMAR_MLP_RL_INVALID;
    rng->state = private_rng.state;
    return VMAR_MLP_RL_OK;
}

vmar_mlp_rl_status vmar_mlp_rl_action(
    const double *scores, const unsigned char *allowed, size_t action_count,
    double epsilon, vmar_mlp_rl_rng *rng, size_t *action) {
    if (!rng) return VMAR_MLP_RL_INVALID;
    g11r_rl_rng private_rng = {rng->state};
    if (g11r_rl_select_action(scores, allowed, action_count, epsilon,
                              &private_rng, action) != G11R_RL_OK)
        return VMAR_MLP_RL_INVALID;
    rng->state = private_rng.state;
    return VMAR_MLP_RL_OK;
}

vmar_mlp_rl_status vmar_mlp_rl_train_batch(
    vmar_mlp_model *online_model, const vmar_mlp_model *frozen_target,
    const vmar_mlp_rl_transition *transitions, size_t count,
    const unsigned char *next_allowed, double gamma,
    vmar_integrator integrator, double time, double step, double eta) {
    g11r_rl_transition *p = as_private(transitions, count);
    if (!p) return VMAR_MLP_RL_INVALID;
    const g11r_rl_status status = g11r_rl_mlp_step(online_model, frozen_target,
        p, count, next_allowed, gamma, integrator, time, step, eta);
    free(p);
    return status == G11R_RL_OK ? VMAR_MLP_RL_OK : VMAR_MLP_RL_INVALID;
}
