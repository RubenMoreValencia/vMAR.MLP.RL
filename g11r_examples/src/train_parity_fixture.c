#include "g11r/mlp_policy.h"
#include <stdio.h>
#include <stdlib.h>

enum { N = 12, INPUTS = 4, OUTPUTS = 3, STEPS = 3 };

static void row(const char *scenario, const char *kind, unsigned step,
                unsigned index, double value) {
    printf("%s,%s,%u,%u,%.17g\n", scenario, kind, step, index, value);
}

static void training_data(g11r_scenario scenario, double x[N * INPUTS],
                          double target[N * OUTPUTS]) {
    g11r_state state = g11r_initial(scenario);
    for (unsigned k = 0; k < N; k++) {
        g11r_features(&state, x + k * INPUTS);
        for (unsigned action = 0; action < OUTPUTS; action++) {
            g11r_transition t;
            if (!g11r_step(scenario, &state, action, &t)) abort();
            target[k * OUTPUTS + action] = t.reward / 12.;
        }
        g11r_transition fixed;
        if (!g11r_step(scenario, &state, 1, &fixed)) abort();
        state = fixed.terminal ? g11r_initial(scenario) : fixed.next;
    }
}

int main(void) {
    puts("scenario,kind,step,index,expected");
    for (unsigned si = 0; si < G11R_SCENARIO_COUNT; si++) {
        g11r_scenario scenario = (g11r_scenario)si;
        const char *name = g11r_name(scenario);
        const size_t widths[] = {INPUTS, 12, OUTPUTS};
        const vmar_activation acts[] = {VMAR_ACT_TANH, VMAR_ACT_IDENTITY};
        vmar_mlp_model *model = vmar_mlp_create(widths, 3, acts, 42 + si);
        if (!model) return 1;
        size_t np = vmar_mlp_parameter_count(model);
        double *grad = malloc(np * sizeof(*grad));
        if (!grad) { vmar_mlp_free(model); return 2; }
        double x[N * INPUTS], y[N * OUTPUTS];
        training_data(scenario, x, y);
        for (unsigned j = 0; j < N * INPUTS; j++) row(name, "input", 0, j + 1, x[j]);
        for (unsigned j = 0; j < N * OUTPUTS; j++) row(name, "target", 0, j + 1, y[j]);
        for (unsigned j = 0; j < np; j++)
            row(name, "theta", 0, j + 1, vmar_mlp_parameters(model)[j]);
        double loss;
        if (vmar_mlp_loss_gradient(model, x, y, N, &loss, grad) != VMAR_OK) return 3;
        row(name, "loss", 0, 1, loss);
        for (unsigned j = 0; j < np; j++) row(name, "gradient", 0, j + 1, grad[j]);
        for (unsigned step = 1; step <= STEPS; step++) {
            if (vmar_mlp_step(model, x, y, N, VMAR_RK4,
                              (step - 1) * 0.1, 0.1, 2.) != VMAR_OK) return 4;
            for (unsigned j = 0; j < np; j++)
                row(name, "theta", step, j + 1, vmar_mlp_parameters(model)[j]);
            if (vmar_mlp_loss_gradient(model, x, y, N, &loss, grad) != VMAR_OK) return 5;
            row(name, "loss", step, 1, loss);
        }
        for (unsigned k = 0; k < 3; k++) {
            double predicted[OUTPUTS];
            if (vmar_mlp_predict(model, &x[k * INPUTS], predicted) != VMAR_OK) return 6;
            for (unsigned j = 0; j < OUTPUTS; j++)
                row(name, "prediction", k + 1, j + 1, predicted[j]);
        }
        free(grad);
        vmar_mlp_free(model);
    }
    return 0;
}
