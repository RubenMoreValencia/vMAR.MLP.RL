#ifndef G11R_RL_MLP_H
#define G11R_RL_MLP_H
#include "g11r/rl.h"
#include "g11r/rl_episode.h"
#include "vmar_mlp/mlp.h"

/* Optional adapter to the existing vMAR.MLP C23 differential trainer.
 * Requires a distinct, frozen target model with same input/output widths.
 * Never mutates target_model. No replay buffer, online target sync or
 * automatic environment loop is implied.
 */
g11r_rl_status g11r_rl_mlp_step(
    vmar_mlp_model *online_model, const vmar_mlp_model *target_model,
    const g11r_rl_transition *transitions, size_t samples,
    const unsigned char *next_allowed, double gamma,
    vmar_integrator integrator, double time, double step, double eta);

typedef struct g11r_rl_learning_trace {
    size_t epoch, experiences;
    double optimizer_time, td_rmse, mlp_loss, parameter_norm;
    int target_synced;
} g11r_rl_learning_trace;

/* Report pre-update TD loss and update online parameters once. Cumulative
 * reward belongs to episode/evaluation traces, not optimizer-time records. */
g11r_rl_status g11r_rl_train_epoch(
    vmar_mlp_model *online, const vmar_mlp_model *frozen_target,
    const g11r_rl_replay *replay, double gamma,
    vmar_integrator integrator, double time, double step, double eta,
    size_t epoch, g11r_rl_learning_trace *trace);

/* Controlled synchronization performed only between optimizer steps.
 * Architectures must be created with identical layer widths/activations. */
g11r_rl_status g11r_rl_sync_target(vmar_mlp_model *target,
                                   const vmar_mlp_model *online);
#endif
