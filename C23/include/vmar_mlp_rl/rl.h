#ifndef VMAR_MLP_RL_RL_H
#define VMAR_MLP_RL_RL_H
#include <stddef.h>
#include <stdint.h>
#include "vmar_mlp/mlp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional experimental C23 extension ABI v0.0.1.
 * No change to vMAR or vMAR.MLP core layouts is required. */
typedef enum vmar_mlp_rl_status {
    VMAR_MLP_RL_OK = 0,
    VMAR_MLP_RL_INVALID = 1
} vmar_mlp_rl_status;

typedef struct vmar_mlp_rl_transition {
    const double *observation;      /* input_width values; caller-owned */
    size_t action;                  /* C convention: zero based */
    double reward;
    const double *next_observation; /* may be NULL only if terminated */
    int terminated;
    int truncated;
} vmar_mlp_rl_transition;

typedef struct vmar_mlp_rl_rng { uint32_t state; } vmar_mlp_rl_rng;

/* One-step Bellman targets, with optional sample-major next-action masks.
 * Both the Q values and masks are frozen snapshots. Terminal episodes do
 * not bootstrap; truncated nonterminal episodes bootstrap. The outputs
 * remain unchanged if any validation fails. */
vmar_mlp_rl_status vmar_mlp_rl_bellman_targets(
    const vmar_mlp_rl_transition *transitions, size_t count,
    const double *frozen_next_q, size_t action_count,
    const unsigned char *next_allowed, double gamma, double *targets);

/* Copy frozen current predictions, replacing only the selected action.
 * vMAR.MLP uses MSE averaged over all action outputs. */
vmar_mlp_rl_status vmar_mlp_rl_full_targets(
    const vmar_mlp_rl_transition *transitions, size_t count,
    const double *frozen_current_q, size_t action_count,
    const double *bellman_targets, double *full_targets);

/* RNG is caller-owned; no hidden global random state. Ties choose the
 * smallest allowed action index. A NULL action mask allows all actions. */
vmar_mlp_rl_status vmar_mlp_rl_seed(vmar_mlp_rl_rng *rng, uint32_t seed);
vmar_mlp_rl_status vmar_mlp_rl_action(
    const double *scores, const unsigned char *allowed, size_t action_count,
    double epsilon, vmar_mlp_rl_rng *rng, size_t *action);

/* Frozen-target differential update. Caller guarantees the target model
 * was constructed with exactly the same layer widths and activations as
 * online_model (only input/output widths can be inspected through current
 * public vMAR.MLP C23). The target model is never mutated here.
 * Experience replay and network synchronisation are intentionally managed
 * outside this public v0.0.1 facade while ABI review is pending. */
vmar_mlp_rl_status vmar_mlp_rl_train_batch(
    vmar_mlp_model *online_model, const vmar_mlp_model *frozen_target,
    const vmar_mlp_rl_transition *transitions, size_t count,
    const unsigned char *next_allowed, double gamma,
    vmar_integrator integrator, double time, double step, double eta);

#ifdef __cplusplus
}
#endif
#endif
