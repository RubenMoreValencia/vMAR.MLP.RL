#include "g11r/rl_mlp.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    const size_t widths[] = {1, 2};
    const vmar_activation acts[] = {VMAR_ACT_IDENTITY};
    vmar_mlp_model *online = vmar_mlp_create(widths, 2, acts, 13);
    vmar_mlp_model *target = vmar_mlp_create(widths, 2, acts, 17);
    assert(online && target);
    for (size_t j = 0; j < vmar_mlp_parameter_count(online); ++j) {
        vmar_mlp_parameters(online)[j] = 0.0;
        vmar_mlp_parameters(target)[j] = 0.0;
    }
    const double observation[] = {0.0};
    const g11r_rl_transition t[] = {{observation, 0, 1, NULL, 1, 0}};
    assert(g11r_rl_mlp_step(online, target, t, 1, NULL, 0.9,
                            VMAR_RK4, 0.0, 0.1, 1.0) == G11R_RL_OK);
    double q[2], frozen[2];
    assert(vmar_mlp_predict(online, observation, q) == VMAR_OK);
    assert(vmar_mlp_predict(target, observation, frozen) == VMAR_OK);
    assert(q[0] > 0.0 && q[0] < 1.0 && fabs(q[1]) < 1e-12);
    assert(fabs(frozen[0]) < 1e-12 && fabs(frozen[1]) < 1e-12);
    g11r_rl_replay replay;
    assert(g11r_rl_replay_init(&replay, 2, 1) == G11R_RL_OK);
    assert(g11r_rl_replay_push(&replay, observation, 0, 1,
                               NULL, 1, 0) == G11R_RL_OK);
    g11r_rl_learning_trace trace;
    assert(g11r_rl_train_epoch(online, target, &replay, 0.9,
                               VMAR_RK4, 0.1, 0.1, 1, 1, &trace) == G11R_RL_OK);
    assert(trace.experiences == 1 && trace.td_rmse > 0 &&
           isfinite(trace.parameter_norm));
    assert(vmar_mlp_predict(target, observation, frozen) == VMAR_OK);
    assert(fabs(frozen[0]) < 1e-12); /* still frozen after learning */
    assert(g11r_rl_sync_target(target, online) == G11R_RL_OK);
    assert(vmar_mlp_predict(target, observation, frozen) == VMAR_OK);
    assert(vmar_mlp_predict(online, observation, q) == VMAR_OK);
    assert(fabs(frozen[0] - q[0]) < 1e-12);
    g11r_rl_replay_free(&replay);
    vmar_mlp_free(online);
    vmar_mlp_free(target);
    puts("G1.1-RL C23 MLP adapter: PASS (frozen target, differential update, controlled sync)");
    return 0;
}
