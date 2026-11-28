#include "g11r/mlp_policy.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* A supervised immediate reward regressor. This is NOT reinforcement learning.
 * Targets come from the declared simulation transition, with no data leakage
 * from evaluation episodes into parameter updates. */
enum { TRAIN_N = 240, TEST_N = 80, INPUTS = 4, ACTIONS = 3, EPOCHS = 80 };

static unsigned next_random(unsigned *seed) {
    *seed = (*seed * 1664525U) + 1013904223U;
    return *seed;
}

static void samples(g11r_scenario s, unsigned seed, unsigned n,
                    double *features, double *targets, g11r_state *states) {
    g11r_state x = g11r_initial(s);
    for (unsigned i = 0; i < n; ++i) {
        if (i % 12 == 0) x = g11r_initial(s);
        states[i] = x;
        g11r_features(&x, &features[i * INPUTS]);
        for (unsigned a = 0; a < ACTIONS; ++a) {
            g11r_transition t;
            if (!g11r_step(s, &x, a, &t)) abort();
            targets[i * ACTIONS + a] = t.reward / 12.;
        }
        unsigned action = (next_random(&seed) >> 8) % ACTIONS;
        g11r_transition t;
        if (!g11r_step(s, &x, action, &t)) abort();
        x = t.next;
        if (t.terminal) x = g11r_initial(s);
    }
}

int main(void) {
    puts("scenario,train_loss,test_value_rmse,test_action_accuracy,fixed_reward,learned_reward,one_step_reference_reward");
    for (unsigned si = 0; si < G11R_SCENARIO_COUNT; ++si) {
        g11r_scenario s = (g11r_scenario)si;
        double x_train[TRAIN_N * INPUTS], y_train[TRAIN_N * ACTIONS];
        double x_test[TEST_N * INPUTS], y_test[TEST_N * ACTIONS];
        g11r_state states_train[TRAIN_N], states_test[TEST_N];
        samples(s, 101U + si, TRAIN_N, x_train, y_train, states_train);
        samples(s, 9001U + si, TEST_N, x_test, y_test, states_test);
        const size_t widths[] = {INPUTS, 12, ACTIONS};
        const vmar_activation activations[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
        vmar_mlp_model *model = vmar_mlp_create(widths, 3, activations, 42 + si);
        if (!model) return 1;
        double time = 0.;
        for (unsigned e = 0; e < EPOCHS; e++) {
            if (vmar_mlp_step(model, x_train, y_train, TRAIN_N,
                              VMAR_RK4, time, 0.1, 2.) != VMAR_OK) {
                vmar_mlp_free(model);
                return 2;
            }
            time += 0.1;
        }
        size_t parameters = vmar_mlp_parameter_count(model);
        double *gradient = calloc(parameters, sizeof(*gradient));
        if (!gradient) { vmar_mlp_free(model); return 3; }
        double train_loss = NAN;
        if (vmar_mlp_loss_gradient(model, x_train, y_train, TRAIN_N,
                                   &train_loss, gradient) != VMAR_OK) return 4;
        free(gradient);
        double se = 0.;
        unsigned correct = 0;
        g11r_mlp_context ctx = {model};
        for (unsigned i = 0; i < TEST_N; i++) {
            double predicted[ACTIONS];
            if (vmar_mlp_predict(model, &x_test[i * INPUTS], predicted) != VMAR_OK) return 5;
            int chosen = g11r_mlp_policy(s, &states_test[i], &ctx);
            int oracle = g11r_reference_policy(s, &states_test[i], NULL);
            if (chosen == oracle) correct++;
            for (unsigned a = 0; a < ACTIONS; a++) {
                double diff = (predicted[a] - y_test[i * ACTIONS + a]) * 12.;
                se += diff * diff;
            }
        }
        g11r_result fixed, learned, oracle;
        if (!g11r_simulate(s, g11r_fixed_policy, NULL, 12, &fixed) ||
            !g11r_simulate(s, g11r_mlp_policy, &ctx, 12, &learned) ||
            !g11r_simulate(s, g11r_reference_policy, NULL, 12, &oracle)) return 6;
        printf("%s,%.12f,%.12f,%.6f,%.12f,%.12f,%.12f\n",
               g11r_name(s), train_loss, sqrt(se / (TEST_N * ACTIONS)),
               (double)correct / TEST_N, fixed.total_reward,
               learned.total_reward, oracle.total_reward);
        vmar_mlp_free(model);
    }
    return 0;
}
