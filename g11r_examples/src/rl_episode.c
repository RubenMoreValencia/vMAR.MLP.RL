#include "g11r/rl_episode.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

g11r_rl_status g11r_rl_replay_init(g11r_rl_replay *b, size_t capacity,
                                   size_t width) {
    if (!b || !capacity || !width || capacity > SIZE_MAX / width ||
        capacity * width > SIZE_MAX / sizeof(double) ||
        capacity > SIZE_MAX / sizeof(g11r_rl_transition)) return G11R_RL_INVALID;
    *b = (g11r_rl_replay){0};
    b->observations = calloc(capacity * width, sizeof(double));
    b->next_observations = calloc(capacity * width, sizeof(double));
    b->transitions = calloc(capacity, sizeof(g11r_rl_transition));
    if (!b->observations || !b->next_observations || !b->transitions) {
        g11r_rl_replay_free(b); return G11R_RL_INVALID;
    }
    b->capacity = capacity;
    b->observation_width = width;
    return G11R_RL_OK;
}

void g11r_rl_replay_free(g11r_rl_replay *b) {
    if (!b) return;
    free(b->observations);
    free(b->next_observations);
    free(b->transitions);
    *b = (g11r_rl_replay){0};
}

g11r_rl_status g11r_rl_replay_push(g11r_rl_replay *b,
                                   const double *obs, size_t action,
                                   double reward, const double *next,
                                   int terminated, int truncated) {
    if (!b || !b->capacity || !obs || (!terminated && !next) ||
        !isfinite(reward) || (terminated != 0 && terminated != 1) ||
        (truncated != 0 && truncated != 1) || (terminated && truncated))
        return G11R_RL_INVALID;
    for (size_t j = 0; j < b->observation_width; ++j)
        if (!isfinite(obs[j]) || (!terminated && !isfinite(next[j])))
            return G11R_RL_INVALID;
    const size_t slot = b->next_slot;
    double *owned_obs = b->observations + slot * b->observation_width;
    double *owned_next = b->next_observations + slot * b->observation_width;
    memcpy(owned_obs, obs, b->observation_width * sizeof(double));
    if (next) memcpy(owned_next, next, b->observation_width * sizeof(double));
    b->transitions[slot] = (g11r_rl_transition){
        owned_obs, action, reward, terminated ? NULL : owned_next,
        terminated, truncated
    };
    b->next_slot = (slot + 1) % b->capacity;
    if (b->count < b->capacity) ++b->count;
    return G11R_RL_OK;
}

g11r_rl_status g11r_rl_run_episode(
    const g11r_rl_environment *env, g11r_rl_policy_fn policy,
    void *policy_ctx, g11r_rl_replay *replay,
    g11r_rl_episode_step *trace, g11r_rl_episode_result *result) {
    if (!env || !policy || !result || !env->reset || !env->step ||
        !env->observation_width || !env->action_count || !env->max_steps ||
        env->observation_width > SIZE_MAX / sizeof(double) ||
        (replay && replay->observation_width != env->observation_width))
        return G11R_RL_INVALID;
    double *obs = calloc(env->observation_width, sizeof(double));
    double *next = calloc(env->observation_width, sizeof(double));
    if (!obs || !next) { free(obs); free(next); return G11R_RL_INVALID; }
    g11r_rl_episode_result local = {0};
    int valid = env->reset(env->context, obs) == 0;
    for (size_t i = 0; valid && i < env->observation_width; ++i)
        valid = isfinite(obs[i]);
    for (size_t k = 0; valid && k < env->max_steps; ++k) {
        size_t action = 0;
        double reward = 0;
        int terminated = 0;
        if (policy(obs, policy_ctx, &action) || action >= env->action_count ||
            env->step(env->context, action, next, &reward, &terminated) ||
            (terminated != 0 && terminated != 1) || !isfinite(reward)) {
            valid = 0; break;
        }
        for (size_t i = 0; i < env->observation_width; ++i)
            if (!isfinite(next[i])) valid = 0;
        if (!valid) break;
        int truncated = !terminated && k + 1 == env->max_steps;
        if (replay && g11r_rl_replay_push(replay, obs, action, reward,
                                          next, terminated, truncated)) {
            valid = 0; break;
        }
        local.steps++;
        local.total_reward += reward;
        local.terminated = terminated;
        local.truncated = truncated;
        if (trace) trace[k] = (g11r_rl_episode_step){
            k, action, reward, local.total_reward, terminated, truncated
        };
        if (terminated || truncated) break;
        memcpy(obs, next, env->observation_width * sizeof(double));
    }
    free(obs); free(next);
    if (!valid || !isfinite(local.total_reward)) return G11R_RL_INVALID;
    *result = local;
    return G11R_RL_OK;
}
