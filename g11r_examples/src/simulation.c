#include "g11r/simulation.h"
#include <math.h>
#include <string.h>

static double clamp(double x, double lo, double hi) {
    return fmin(hi, fmax(lo, x));
}

const char *g11r_name(g11r_scenario s) {
    static const char *names[] = {
        "explorer", "reservoir", "regime_detection", "factory", "rescue"
    };
    return (unsigned)s < G11R_SCENARIO_COUNT ? names[s] : "invalid";
}

unsigned g11r_action_count(g11r_scenario s) {
    return (unsigned)s < G11R_SCENARIO_COUNT ? 3U : 0U;
}

g11r_state g11r_initial(g11r_scenario s) {
    g11r_state x = {{0., 0., 0.}, 0};
    switch (s) {
        case G11R_EXPLORER: x.state[1] = 10.; break; /* location, energy, hazard */
        case G11R_RESERVOIR: x.state[0] = 6.; break; /* stored water, demand, inflow */
        case G11R_REGIME: x.state[0] = 0.; break; /* observed signal, estimate, regime */
        case G11R_FACTORY: x.state[0] = 4.; break; /* stock, demand, backorder */
        case G11R_RESCUE: x.state[1] = 10.; x.state[2] = 4.; break; /* progress, energy, urgency */
        default: break;
    }
    return x;
}

int g11r_step(g11r_scenario s, const g11r_state *x, unsigned a,
              g11r_transition *out) {
    if (!x || !out || g11r_action_count(s) == 0 || a >= 3) return 0;
    g11r_transition t = {.next = *x, .reward = 0., .terminal = 0};
    double *z = t.next.state;
    const double *v = x->state;
    unsigned k = x->time;
    switch (s) {
        case G11R_EXPLORER: {
            const double move[] = {0., 1., 2.};
            const double cost[] = {0.2, 1., 2.2};
            double hazard = ((k + 2) % 5 == 0) ? 1. : 0.;
            z[0] = clamp(v[0] + move[a], 0., 8.);
            z[1] = clamp(v[1] - cost[a], 0., 10.);
            z[2] = hazard;
            t.reward = 2. * (z[0] - v[0]) - cost[a] - ((a == 2 && hazard > 0.) ? 3. : 0.);
            t.terminal = z[0] >= 8. || z[1] <= 0.;
            break;
        }
        case G11R_RESERVOIR: {
            const double release[] = {0., 1.5, 3.};
            double demand = 1.5 + (k % 4 == 0 ? 1. : 0.);
            double inflow = (k % 6 < 2 ? 2.5 : 0.7);
            double actual = fmin(v[0] + inflow, release[a]);
            z[0] = clamp(v[0] + inflow - actual, 0., 12.);
            z[1] = demand;
            z[2] = inflow;
            t.reward = -2. * fabs(demand - actual) - 0.1 * fabs(6. - z[0]);
            break;
        }
        case G11R_REGIME: {
            double regime = (k / 5) % 2 == 0 ? 1. : -1.;
            double signal = regime + 0.2 * sin((double)k);
            z[0] = signal;
            z[1] = 0.7 * v[1] + 0.3 * signal;
            z[2] = regime;
            /* 0 = negative, 1 = wait, 2 = positive. */
            t.reward = a == 1 ? -0.2 : (a == (regime > 0. ? 2U : 0U) ? 1. : -1.);
            break;
        }
        case G11R_FACTORY: {
            const double production[] = {0., 2., 4.};
            double demand = 2. + (k % 4 == 1 ? 2. : 0.);
            double available = v[0] + production[a];
            double deficit = fmax(0., demand - available);
            z[0] = fmax(0., available - demand);
            z[1] = demand;
            z[2] = deficit;
            t.reward = -3. * deficit - 0.3 * production[a] - 0.2 * z[0];
            break;
        }
        case G11R_RESCUE: {
            const double progress[] = {0., 1., 2.};
            const double cost[] = {0.2, 0.8, 1.8};
            double danger = k % 3 == 2 ? 2. : 0.;
            z[0] = clamp(v[0] + progress[a], 0., 8.);
            z[1] = fmax(0., v[1] - cost[a]);
            z[2] = fmax(0., v[2] - 0.35);
            t.reward = 2. * progress[a] - cost[a] - (a == 2 ? danger : 0.);
            t.terminal = z[0] >= 8. || z[1] <= 0. || z[2] <= 0.;
            break;
        }
        default: return 0;
    }
    t.next.time++;
    *out = t;
    return 1;
}

int g11r_fixed_policy(g11r_scenario s, const g11r_state *x, void *ctx) {
    (void)s; (void)x; (void)ctx;
    return 1;
}

/* A transparent one-step reference, NOT a learned neural policy or
 * global optimum; useful only as a reproducible comparator. */
int g11r_reference_policy(g11r_scenario s, const g11r_state *x, void *ctx) {
    (void)ctx;
    double best = -INFINITY;
    int choice = 0;
    for (unsigned a = 0; a < g11r_action_count(s); a++) {
        g11r_transition t;
        if (!g11r_step(s, x, a, &t)) return -1;
        if (t.reward > best) { best = t.reward; choice = (int)a; }
    }
    return choice;
}

int g11r_simulate(g11r_scenario s, g11r_policy policy, void *ctx,
                  unsigned horizon, g11r_result *out) {
    if (!policy || !out || !g11r_action_count(s) || !horizon) return 0;
    g11r_result r = {0};
    g11r_state x = g11r_initial(s);
    for (unsigned k = 0; k < horizon; k++) {
        int action = policy(s, &x, ctx);
        g11r_transition t;
        if (action < 0 || !g11r_step(s, &x, (unsigned)action, &t)) {
            r.invalid_actions++;
            break;
        }
        r.total_reward += t.reward;
        r.steps++;
        x = t.next;
        if (t.terminal) { r.terminal = 1; break; }
    }
    r.final_state = x;
    *out = r;
    return r.invalid_actions == 0;
}
