#ifndef VMAR_MLP_RL_FFI_H
#define VMAR_MLP_RL_FFI_H
#include "vmar_mlp_rl/rl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Stable-shape C ABI bridge for Python and other FFI clients. The handles
 * own their model and immutable architecture descriptor. A handle returned
 * by create must be released exactly once by free. Not thread-safe. */
typedef struct vmar_mlp_rl_ffi_model vmar_mlp_rl_ffi_model;
unsigned vmar_mlp_rl_ffi_version(void);
vmar_mlp_rl_ffi_model *vmar_mlp_rl_ffi_create(
    const size_t *widths, size_t width_count,
    const int *activations, uint64_t seed);
void vmar_mlp_rl_ffi_free(vmar_mlp_rl_ffi_model *model);
size_t vmar_mlp_rl_ffi_input_width(const vmar_mlp_rl_ffi_model *model);
size_t vmar_mlp_rl_ffi_output_width(const vmar_mlp_rl_ffi_model *model);
size_t vmar_mlp_rl_ffi_parameter_count(const vmar_mlp_rl_ffi_model *model);
int vmar_mlp_rl_ffi_get_parameters(const vmar_mlp_rl_ffi_model *model,
                                   double *out, size_t count);
int vmar_mlp_rl_ffi_set_parameters(vmar_mlp_rl_ffi_model *model,
                                   const double *values, size_t count);
int vmar_mlp_rl_ffi_predict(const vmar_mlp_rl_ffi_model *model,
                            const double *input, double *output);
int vmar_mlp_rl_ffi_loss_gradient(const vmar_mlp_rl_ffi_model *model,
    const double *x, const double *y, size_t samples,
    double *loss, double *gradient);
int vmar_mlp_rl_ffi_supervised_step(vmar_mlp_rl_ffi_model *model,
    const double *x, const double *y, size_t samples,
    int integrator, double time, double step, double eta);
/* Model descriptions, including all layer widths/activations, must match.
 * No target modification occurs during train_batch. */
int vmar_mlp_rl_ffi_sync_target(vmar_mlp_rl_ffi_model *target,
                                const vmar_mlp_rl_ffi_model *online);
int vmar_mlp_rl_ffi_train_batch(vmar_mlp_rl_ffi_model *online,
    const vmar_mlp_rl_ffi_model *target,
    const vmar_mlp_rl_transition *transitions, size_t samples,
    const unsigned char *next_allowed, double gamma, int integrator,
    double time, double step, double eta);

/* Five *consumer* scenarios retained for examples, not mathematical core.
 * zero-based action, scenario IDs 0..4, three physical state coordinates. */
int vmar_mlp_rl_ffi_scenario_initial(int scenario,
                                     double out_state[3], unsigned *time);
int vmar_mlp_rl_ffi_scenario_step(int scenario, const double state[3],
    unsigned time, size_t action, double next_state[3], unsigned *next_time,
    double *reward, int *terminated);
int vmar_mlp_rl_ffi_scenario_reference(int scenario,
    const double state[3], unsigned time, size_t *action);

#ifdef __cplusplus
}
#endif
#endif
