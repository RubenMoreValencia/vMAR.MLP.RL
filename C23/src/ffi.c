#include "vmar_mlp_rl/ffi.h"
#include "g11r/simulation.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

struct vmar_mlp_rl_ffi_model {
    vmar_mlp_model *model;
    size_t depth;
    size_t *widths;
    vmar_activation *activations;
};

unsigned vmar_mlp_rl_ffi_version(void) { return 1u; }

vmar_mlp_rl_ffi_model *vmar_mlp_rl_ffi_create(
    const size_t *widths, size_t width_count,
    const int *activations, uint64_t seed) {
    if (!widths || !activations || width_count < 2 ||
        width_count > SIZE_MAX / sizeof(size_t) ||
        width_count - 1 > SIZE_MAX / sizeof(vmar_activation)) return NULL;
    vmar_mlp_rl_ffi_model *result = calloc(1, sizeof(*result));
    if (!result) return NULL;
    result->widths = malloc(width_count * sizeof(size_t));
    result->activations = malloc((width_count - 1) * sizeof(vmar_activation));
    if (!result->widths || !result->activations) goto failed;
    for (size_t i = 0; i < width_count; ++i) {
        if (!widths[i]) goto failed;
        result->widths[i] = widths[i];
    }
    for (size_t i = 0; i < width_count - 1; ++i) {
        if (activations[i] < VMAR_ACT_TANH ||
            activations[i] > VMAR_ACT_LEAKY_RELU) goto failed;
        result->activations[i] = (vmar_activation)activations[i];
    }
    result->depth = width_count;
    result->model = vmar_mlp_create(result->widths, width_count,
                                    result->activations, seed);
    if (!result->model) goto failed;
    return result;
failed:
    vmar_mlp_rl_ffi_free(result);
    return NULL;
}

void vmar_mlp_rl_ffi_free(vmar_mlp_rl_ffi_model *m) {
    if (!m) return;
    vmar_mlp_free(m->model);
    free(m->widths); free(m->activations); free(m);
}

size_t vmar_mlp_rl_ffi_input_width(const vmar_mlp_rl_ffi_model *m) {
    return m ? vmar_mlp_input_width(m->model) : 0;
}
size_t vmar_mlp_rl_ffi_output_width(const vmar_mlp_rl_ffi_model *m) {
    return m ? vmar_mlp_output_width(m->model) : 0;
}
size_t vmar_mlp_rl_ffi_parameter_count(const vmar_mlp_rl_ffi_model *m) {
    return m ? vmar_mlp_parameter_count(m->model) : 0;
}
int vmar_mlp_rl_ffi_get_parameters(const vmar_mlp_rl_ffi_model *m,
                                   double *out, size_t count) {
    if (!m || !out || count != vmar_mlp_parameter_count(m->model)) return 1;
    memcpy(out, vmar_mlp_parameters(m->model), count * sizeof(double));
    return 0;
}
int vmar_mlp_rl_ffi_set_parameters(vmar_mlp_rl_ffi_model *m,
                                   const double *values, size_t count) {
    if (!m || !values || count != vmar_mlp_parameter_count(m->model)) return 1;
    for (size_t i = 0; i < count; ++i) if (!isfinite(values[i])) return 1;
    memcpy(vmar_mlp_parameters(m->model), values, count * sizeof(double));
    return 0;
}
int vmar_mlp_rl_ffi_predict(const vmar_mlp_rl_ffi_model *m,
                            const double *input, double *output) {
    return m && input && output &&
        vmar_mlp_predict(m->model, input, output) == VMAR_OK ? 0 : 1;
}
int vmar_mlp_rl_ffi_loss_gradient(const vmar_mlp_rl_ffi_model *m,
    const double *x, const double *y, size_t samples,
    double *loss, double *gradient) {
    return m && x && y && samples && loss && gradient &&
        vmar_mlp_loss_gradient(m->model, x, y, samples, loss, gradient) == VMAR_OK
        ? 0 : 1;
}
int vmar_mlp_rl_ffi_supervised_step(vmar_mlp_rl_ffi_model *m,
    const double *x, const double *y, size_t samples,
    int integrator, double time, double step, double eta) {
    return m && x && y && samples &&
        vmar_mlp_step(m->model, x, y, samples, (vmar_integrator)integrator,
                       time, step, eta) == VMAR_OK ? 0 : 1;
}

static int compatible(const vmar_mlp_rl_ffi_model *a,
                      const vmar_mlp_rl_ffi_model *b) {
    if (!a || !b || a->depth != b->depth) return 0;
    for (size_t i = 0; i < a->depth; ++i)
        if (a->widths[i] != b->widths[i]) return 0;
    for (size_t i = 0; i < a->depth - 1; ++i)
        if (a->activations[i] != b->activations[i]) return 0;
    return 1;
}

int vmar_mlp_rl_ffi_sync_target(vmar_mlp_rl_ffi_model *target,
                                const vmar_mlp_rl_ffi_model *online) {
    if (!compatible(target, online) || target == online) return 1;
    const size_t count = vmar_mlp_parameter_count(online->model);
    const double *values = vmar_mlp_parameters(online->model);
    return vmar_mlp_rl_ffi_set_parameters(target, values, count);
}

int vmar_mlp_rl_ffi_train_batch(vmar_mlp_rl_ffi_model *online,
    const vmar_mlp_rl_ffi_model *target,
    const vmar_mlp_rl_transition *transitions, size_t samples,
    const unsigned char *next_allowed, double gamma, int integrator,
    double time, double step, double eta) {
    if (!compatible(online, target) || online == target) return 1;
    return vmar_mlp_rl_train_batch(online->model, target->model,
        transitions, samples, next_allowed, gamma,
        (vmar_integrator)integrator, time, step, eta) == VMAR_MLP_RL_OK ? 0 : 1;
}

int vmar_mlp_rl_ffi_scenario_initial(int scenario,
                                     double out_state[3], unsigned *time) {
    if (!out_state || !time || scenario < 0 || scenario >= G11R_SCENARIO_COUNT)
        return 1;
    g11r_state s = g11r_initial((g11r_scenario)scenario);
    memcpy(out_state, s.state, 3 * sizeof(double));
    *time = s.time;
    return 0;
}
int vmar_mlp_rl_ffi_scenario_step(int scenario, const double state[3],
    unsigned time, size_t action, double next_state[3], unsigned *next_time,
    double *reward, int *terminated) {
    if (!state || !next_state || !next_time || !reward || !terminated ||
        scenario < 0 || scenario >= G11R_SCENARIO_COUNT || action >= 3) return 1;
    for (size_t j = 0; j < 3; ++j) if (!isfinite(state[j])) return 1;
    g11r_state s = {{state[0], state[1], state[2]}, time};
    g11r_transition next;
    if (!g11r_step((g11r_scenario)scenario, &s, (unsigned)action, &next))
        return 1;
    memcpy(next_state, next.next.state, 3 * sizeof(double));
    *next_time = next.next.time;
    *reward = next.reward;
    *terminated = next.terminal;
    return 0;
}
int vmar_mlp_rl_ffi_scenario_reference(int scenario,
    const double state[3], unsigned time, size_t *action) {
    if (!state || !action || scenario < 0 || scenario >= G11R_SCENARIO_COUNT)
        return 1;
    g11r_state s = {{state[0], state[1], state[2]}, time};
    int a = g11r_reference_policy((g11r_scenario)scenario, &s, NULL);
    if (a < 0) return 1;
    *action = (size_t)a;
    return 0;
}
