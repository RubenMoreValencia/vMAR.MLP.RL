#include "g11r/rl_episode.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

typedef struct { size_t position; } small_env;

static int reset(void *ctx, double *obs) {
    small_env *env = ctx;
    env->position = 0;
    obs[0] = 1; obs[1] = 0; obs[2] = 0;
    return 0;
}
static int step(void *ctx, size_t action, double *next,
                double *reward, int *terminal) {
    small_env *env = ctx;
    if (action > 1) return -1;
    if (action && env->position < 2) env->position++;
    for (size_t j = 0; j < 3; ++j) next[j] = (j == env->position) ? 1. : 0.;
    *terminal = env->position == 2;
    *reward = *terminal ? 1. : -0.1;
    return 0;
}
static int stay(const double *obs, void *ctx, size_t *action) {
    (void)obs; (void)ctx; *action = 0; return 0;
}
static int advance(const double *obs, void *ctx, size_t *action) {
    (void)obs; (void)ctx; *action = 1; return 0;
}

int main(void) {
    small_env state = {0};
    g11r_rl_environment env = {3, 2, 4, &state, reset, step};
    g11r_rl_replay replay;
    assert(g11r_rl_replay_init(&replay, 3, 3) == G11R_RL_OK);
    g11r_rl_episode_result result;
    g11r_rl_episode_step trace[4];
    assert(g11r_rl_run_episode(&env, stay, NULL, &replay, trace, &result)
           == G11R_RL_OK);
    assert(result.steps == 4 && !result.terminated && result.truncated);
    assert(fabs(result.total_reward + 0.4) < 1e-12);
    assert(replay.count == 3); /* FIFO eviction, not neural memory */
    assert(replay.transitions[0].truncated == 1);
    assert(g11r_rl_run_episode(&env, advance, NULL, NULL, trace, &result)
           == G11R_RL_OK);
    assert(result.steps == 2 && result.terminated && !result.truncated);
    assert(fabs(result.total_reward - 0.9) < 1e-12);
    assert(replay.count == 3); /* evaluation never writes replay */
    g11r_rl_replay_free(&replay);
    puts("G1.1-RL episode/replay/frozen-evaluation contracts: PASS");
    return 0;
}
