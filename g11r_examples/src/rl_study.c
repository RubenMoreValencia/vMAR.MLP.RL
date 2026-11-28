#include "g11r/rl_mlp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Two forward moves yield a delayed terminal reward. Waiting costs -0.1.
 * The learner must infer future value from nonterminal transitions. */
typedef struct { size_t position; } chain_env;
typedef struct { size_t episode, call; } collector;

static int reset(void *context, double *observation) {
    chain_env *env = context;
    env->position = 0;
    for (size_t i = 0; i < 3; ++i) observation[i] = i == 0 ? 1. : 0.;
    return 0;
}
static int step(void *context, size_t action, double *next,
                double *reward, int *terminated) {
    chain_env *env = context;
    if (action >= 2) return -1;
    if (action == 1 && env->position < 2) env->position++;
    for (size_t i = 0; i < 3; ++i) next[i] = i == env->position ? 1. : 0.;
    *terminated = env->position == 2;
    *reward = *terminated ? 1. : -0.1;
    return 0;
}
static int collect_policy(const double *observation, void *context, size_t *action) {
    (void)observation;
    collector *p = context;
    *action = (p->episode + p->call++) % 2;
    return 0;
}
static int fixed_policy(const double *observation, void *context, size_t *action) {
    (void)observation;
    *action = *(size_t *)context;
    return 0;
}
static int neural_policy(const double *observation, void *context, size_t *action) {
    double scores[2];
    if (vmar_mlp_predict(context, observation, scores) != VMAR_OK) return -1;
    *action = scores[1] > scores[0] ? 1 : 0;
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--trace") &&
                     strcmp(argv[1], "--parameters"))) {
        fputs("Usage: g11r_rl_study [--trace|--parameters]\n", stderr); return 2;
    }
    const int verbose = argc == 2 && strcmp(argv[1], "--trace") == 0;
    const int parameters = argc == 2 && strcmp(argv[1], "--parameters") == 0;
    const size_t widths[] = {3, 2};
    const vmar_activation activations[] = {VMAR_ACT_IDENTITY};
    vmar_mlp_model *online = vmar_mlp_create(widths, 2, activations, 15);
    vmar_mlp_model *target = vmar_mlp_create(widths, 2, activations, 17);
    g11r_rl_replay replay = {0};
    chain_env state = {0};
    g11r_rl_environment env = {3, 2, 6, &state, reset, step};
    g11r_rl_episode_result result;
    collector policy = {0};
    if (!online || !target || g11r_rl_replay_init(&replay, 512, 3)) return 2;
    for (size_t i = 0; i < vmar_mlp_parameter_count(online); ++i)
        vmar_mlp_parameters(online)[i] = 0.0;
    if (g11r_rl_sync_target(target, online)) return 2;

    /* The replay is a fixed, predeclared experience population; training
     * never adds future evaluation episodes to this population. */
    for (size_t i = 0; i < 12; ++i) {
        policy = (collector){i, 0};
        if (g11r_rl_run_episode(&env, collect_policy, &policy,
                                 &replay, NULL, &result)) return 2;
    }
    if (verbose) puts("epoch,optimizer_time,td_rmse,mlp_loss,parameter_norm,target_synced");
    if (parameters) puts("epoch,index,theta");
    g11r_rl_learning_trace t = {0};
    const double dt = 0.1, eta = 3.0, gamma = 0.9;
    for (size_t epoch = 1; epoch <= 360; ++epoch) {
        if (g11r_rl_train_epoch(online, target, &replay, gamma,
                                VMAR_RK4, (epoch-1)*dt, dt, eta, epoch, &t)) return 2;
        if (epoch % 15 == 0) {
            if (g11r_rl_sync_target(target, online)) return 2;
            t.target_synced = 1;
        }
        if (verbose) printf("%zu,%.12f,%.12f,%.12f,%.12f,%d\n",
                            t.epoch, t.optimizer_time, t.td_rmse,
                            t.mlp_loss, t.parameter_norm, t.target_synced);
        if (parameters) {
            for (size_t j = 0; j < vmar_mlp_parameter_count(online); ++j)
                printf("%zu,%zu,%.16g\n", epoch, j + 1, vmar_mlp_parameters(online)[j]);
        }
    }
    size_t stay = 0, advance = 1;
    g11r_rl_episode_result fixed, reference, learned;
    if (g11r_rl_run_episode(&env, fixed_policy, &stay, NULL, NULL, &fixed) ||
        g11r_rl_run_episode(&env, fixed_policy, &advance, NULL, NULL, &reference) ||
        g11r_rl_run_episode(&env, neural_policy, online, NULL, NULL, &learned)) return 2;
    if (verbose) fputs("# summary: policy,steps,reward,terminated\n", stdout);
    else if (parameters) fputs("# summary follows\n", stdout);
    else puts("policy,steps,total_reward,terminated");
    printf("fixed,%zu,%.12f,%d\n", fixed.steps, fixed.total_reward, fixed.terminated);
    printf("one_step_reference,%zu,%.12f,%d\n", reference.steps,
           reference.total_reward, reference.terminated);
    printf("learned,%zu,%.12f,%d\n", learned.steps, learned.total_reward, learned.terminated);
    if (!(learned.total_reward > fixed.total_reward &&
          learned.total_reward <= reference.total_reward + 1e-9)) return 1;
    g11r_rl_replay_free(&replay);
    vmar_mlp_free(online); vmar_mlp_free(target);
    return 0;
}
