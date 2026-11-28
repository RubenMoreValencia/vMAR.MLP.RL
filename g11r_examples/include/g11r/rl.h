#ifndef G11R_RL_H
#define G11R_RL_H

#include <stddef.h>
#include <stdint.h>

/* Experimental RL consumer interface, deliberately outside public vMAR.MLP. */
typedef enum g11r_rl_status {
    G11R_RL_OK = 0,
    G11R_RL_INVALID = 1
} g11r_rl_status;

typedef struct g11r_rl_transition {
    const double *observation;       /* observation_width coordinates */
    size_t action;                   /* zero based */
    double reward;
    const double *next_observation;  /* may be NULL only if terminated */
    int terminated;                  /* physical terminal state */
    int truncated;                   /* artificial episode limit */
} g11r_rl_transition;

/* Caller owns buffers; all observations and Q scores must be finite.
 * Each Q vector has action_count entries, sample-major. When terminated,
 * next_scores may be NULL. A truncated nonterminal transition bootstraps.
 * next_allowed may be NULL (all actions allowed). All outputs committed
 * only on success. Target y = reward + gamma * max_allowed(next_scores).
 */
g11r_rl_status g11r_rl_bellman_targets(
    const g11r_rl_transition *transitions, size_t samples,
    const double *next_scores, size_t action_count,
    const unsigned char *next_allowed, double gamma, double *targets);

/* Produce full sample-major MLP targets from a fixed snapshot of current Q.
 * Only each selected action is replaced; this preserves the existing
 * output-averaged MSE and its 1/action_count gradient scale.
 */
g11r_rl_status g11r_rl_mlp_targets(
    const g11r_rl_transition *transitions, size_t samples,
    const double *current_scores, size_t action_count,
    const double *bellman_targets, double *full_targets);

/* Park-Miller RNG: reproducible in C23 and R without 64-bit R integers.
 * Seed must be 1..2147483646. One random draw per greedy/explore test;
 * an additional draw is consumed only for random action selection.
 */
typedef struct g11r_rl_rng { uint32_t state; } g11r_rl_rng;
g11r_rl_status g11r_rl_seed(g11r_rl_rng *rng, uint32_t seed);
g11r_rl_status g11r_rl_select_action(
    const double *scores, const unsigned char *allowed, size_t action_count,
    double epsilon, g11r_rl_rng *rng, size_t *action);

#endif
