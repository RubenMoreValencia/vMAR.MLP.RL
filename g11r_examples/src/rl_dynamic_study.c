#include "g11r/rl_mlp.h"
#include "g11r/simulation.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Two representative existing application environments; deliberately not
 * library primitives. Observations use state/12 and periodic time/12. */
typedef struct {
    g11r_scenario scenario;
    g11r_state current;
    int holdout;
} dynamic_env;
typedef struct { g11r_rl_rng rng; } random_policy;

static void features(const g11r_state *s, double *out) {
    for (size_t j = 0; j < 3; ++j) out[j] = s->state[j] / 12.;
    out[3] = (double)(s->time % 12) / 12.;
}
static int reset(void *ctx, double *obs) {
    dynamic_env *e = ctx;
    e->current = g11r_initial(e->scenario);
    if (e->holdout) {
        e->current.state[0] = e->scenario == G11R_RESERVOIR ? 4.5 : 2.;
        e->current.time = 1;
    }
    features(&e->current, obs);
    return 0;
}
static int step(void *ctx, size_t action, double *next,
                double *reward, int *terminated) {
    dynamic_env *e = ctx;
    g11r_transition t;
    if (!g11r_step(e->scenario, &e->current, (unsigned)action, &t)) return -1;
    e->current = t.next;
    features(&e->current, next);
    *reward = t.reward;
    *terminated = t.terminal;
    return 0;
}
static int random_action(const double *obs, void *context, size_t *action) {
    (void)obs;
    random_policy *p = context;
    const double scores[] = {0, 0, 0};
    return g11r_rl_select_action(scores, NULL, 3, 1., &p->rng, action)
           == G11R_RL_OK ? 0 : -1;
}
static int fixed_action(const double *obs, void *context, size_t *action) {
    (void)obs; (void)context;
    *action = 1;
    return 0;
}
static int greedy_reference(const double *obs, void *context, size_t *action) {
    (void)obs;
    dynamic_env *e = context;
    int chosen = g11r_reference_policy(e->scenario, &e->current, NULL);
    if (chosen < 0) return -1;
    *action = (size_t)chosen;
    return 0;
}
static int neural_action(const double *obs, void *context, size_t *action) {
    double q[3];
    if (vmar_mlp_predict(context, obs, q) != VMAR_OK) return -1;
    *action = 0;
    for (size_t a = 1; a < 3; ++a) if (q[a] > q[*action]) *action = a;
    return 0;
}

static int run(g11r_scenario scenario, int trace) {
    dynamic_env e = {scenario, {{0}, 0}, 0};
    g11r_rl_environment env = {4, 3, 12, &e, reset, step};
    g11r_rl_replay replay = {0};
    const size_t widths[] = {4, 3};
    const vmar_activation activation[] = {VMAR_ACT_IDENTITY};
    vmar_mlp_model *online = vmar_mlp_create(widths, 2, activation, 12);
    vmar_mlp_model *target = vmar_mlp_create(widths, 2, activation, 14);
    if (!online || !target || g11r_rl_replay_init(&replay, 256, 4)) return 1;
    for (size_t j = 0; j < vmar_mlp_parameter_count(online); ++j)
        vmar_mlp_parameters(online)[j] = 0.;
    if (g11r_rl_sync_target(target, online)) return 1;
    random_policy policy;
    if (g11r_rl_seed(&policy.rng, 12345)) return 1;
    g11r_rl_episode_result result;
    for (size_t i = 0; i < 8; ++i)
        if (g11r_rl_run_episode(&env, random_action, &policy,
                                &replay, NULL, &result)) return 1;
    g11r_rl_learning_trace last = {0};
    for (size_t epoch = 1; epoch <= 100; ++epoch) {
        if (g11r_rl_train_epoch(online, target, &replay, 0.8,
            VMAR_RK4, (epoch-1)*0.07, 0.07, 1.0, epoch, &last)) return 1;
        if (epoch % 10 == 0 && g11r_rl_sync_target(target, online)) return 1;
    }
    e.holdout = 1;
    g11r_rl_episode_result fixed, ref, learned;
    if (g11r_rl_run_episode(&env, fixed_action, NULL, NULL, NULL, &fixed) ||
        g11r_rl_run_episode(&env, greedy_reference, &e, NULL, NULL, &ref) ||
        g11r_rl_run_episode(&env, neural_action, online, NULL, NULL, &learned))
        return 1;
    if (!isfinite(fixed.total_reward) || !isfinite(ref.total_reward) ||
        !isfinite(learned.total_reward) || !isfinite(last.td_rmse)) return 1;
    printf("%s,%zu,%zu,%.9f,%.9f,%.9f,%.9f,%.9f\n",
           g11r_name(scenario), replay.count, last.epoch,
           fixed.total_reward, ref.total_reward, learned.total_reward,
           last.td_rmse, last.parameter_norm);
    if (trace) fprintf(stderr,
        "C23 %s: train and holdout initial states/time are distinct; no superiority claim\n",
        g11r_name(scenario));
    vmar_mlp_free(online); vmar_mlp_free(target);
    g11r_rl_replay_free(&replay);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--verbose"))) return 2;
    puts("scenario,experiences,epochs,fixed_reward,reference_reward,learned_reward,final_td_rmse,parameter_norm");
    if (run(G11R_RESERVOIR, argc == 2) || run(G11R_FACTORY, argc == 2)) return 1;
    return 0;
}
