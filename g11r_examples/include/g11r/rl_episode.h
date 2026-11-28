#ifndef G11R_RL_EPISODE_H
#define G11R_RL_EPISODE_H

#include "g11r/rl.h"

/* Experience buffer owns observations independently from neural memory.
 * Ring eviction is FIFO; transitions retain pointers to owned slots. */
typedef struct g11r_rl_replay {
    size_t capacity, count, next_slot, observation_width;
    double *observations, *next_observations;
    g11r_rl_transition *transitions;
} g11r_rl_replay;

g11r_rl_status g11r_rl_replay_init(g11r_rl_replay *buffer,
                                   size_t capacity, size_t observation_width);
void g11r_rl_replay_free(g11r_rl_replay *buffer);
g11r_rl_status g11r_rl_replay_push(g11r_rl_replay *buffer,
                                   const double *observation, size_t action,
                                   double reward, const double *next_observation,
                                   int terminated, int truncated);

typedef int (*g11r_rl_reset_fn)(void *context, double *observation);
typedef int (*g11r_rl_step_fn)(void *context, size_t action,
                               double *next_observation, double *reward,
                               int *terminated);
typedef int (*g11r_rl_policy_fn)(const double *observation, void *context,
                                 size_t *action);

typedef struct g11r_rl_environment {
    size_t observation_width, action_count, max_steps;
    void *context;
    g11r_rl_reset_fn reset;
    g11r_rl_step_fn step;
} g11r_rl_environment;

typedef struct g11r_rl_episode_step {
    size_t interaction;
    size_t action;
    double reward, cumulative_reward;
    int terminated, truncated;
} g11r_rl_episode_step;

typedef struct g11r_rl_episode_result {
    size_t steps;
    double total_reward;
    int terminated, truncated;
} g11r_rl_episode_result;

/* No model updates: the policy is read-only by contract. Replay NULL means
 * evaluation; otherwise collect copies of transitions into caller buffer.
 * trace must hold at least env->max_steps records if non-NULL. */
g11r_rl_status g11r_rl_run_episode(
    const g11r_rl_environment *environment, g11r_rl_policy_fn policy,
    void *policy_context, g11r_rl_replay *replay,
    g11r_rl_episode_step *trace, g11r_rl_episode_result *result);

#endif
