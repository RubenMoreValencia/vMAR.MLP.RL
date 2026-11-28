#include "g11r/rl.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static double random01(g11r_rl_rng *rng) {
    const uint64_t candidate = (uint64_t)rng->state * 16807u;
    rng->state = (uint32_t)(candidate % 2147483647u);
    return (double)rng->state / 2147483647.0;
}

g11r_rl_status g11r_rl_seed(g11r_rl_rng *rng, uint32_t seed) {
    if (!rng || seed == 0u || seed >= 2147483647u) return G11R_RL_INVALID;
    rng->state = seed;
    return G11R_RL_OK;
}

g11r_rl_status g11r_rl_bellman_targets(
    const g11r_rl_transition *transitions, size_t samples,
    const double *next_scores, size_t action_count,
    const unsigned char *next_allowed, double gamma, double *targets) {
    if (!transitions || !targets || samples == 0 || action_count == 0 ||
        !isfinite(gamma) || gamma < 0 || gamma > 1 ||
        samples > SIZE_MAX / action_count) return G11R_RL_INVALID;
    for (size_t i = 0; i < samples; ++i) {
        const g11r_rl_transition *t = &transitions[i];
        if (!isfinite(t->reward) || t->action >= action_count ||
            (t->terminated != 0 && t->terminated != 1) ||
            (t->truncated != 0 && t->truncated != 1) ||
            (t->terminated && t->truncated) ||
            (!t->terminated && (!t->next_observation || !next_scores)))
            return G11R_RL_INVALID;
        if (!t->terminated) {
            int found = 0;
            for (size_t a = 0; a < action_count; ++a) {
                if (next_allowed && !next_allowed[i * action_count + a]) continue;
                if (!isfinite(next_scores[i * action_count + a]))
                    return G11R_RL_INVALID;
                found = 1;
            }
            if (!found) return G11R_RL_INVALID;
        }
        /* Also ensure target remains finite if reward + discounted Q overflows. */
        double y = t->reward;
        if (!t->terminated) {
            double best = -INFINITY;
            for (size_t a = 0; a < action_count; ++a) {
                if (!next_allowed || next_allowed[i * action_count + a]) {
                    double q = next_scores[i * action_count + a];
                    if (q > best) best = q;
                }
            }
            y += gamma * best;
        }
        if (!isfinite(y)) return G11R_RL_INVALID;
    }
    for (size_t i = 0; i < samples; ++i) {
        double y = transitions[i].reward;
        if (!transitions[i].terminated) {
            double best = -INFINITY;
            for (size_t a = 0; a < action_count; ++a) {
                if (!next_allowed || next_allowed[i * action_count + a]) {
                    double q = next_scores[i * action_count + a];
                    if (q > best) best = q;
                }
            }
            y += gamma * best;
        }
        targets[i] = y;
    }
    return G11R_RL_OK;
}

g11r_rl_status g11r_rl_mlp_targets(
    const g11r_rl_transition *transitions, size_t samples,
    const double *current_scores, size_t action_count,
    const double *bellman_targets, double *full_targets) {
    if (!transitions || !current_scores || !bellman_targets || !full_targets ||
        samples == 0 || action_count == 0 || samples > SIZE_MAX / action_count ||
        full_targets == current_scores) return G11R_RL_INVALID;
    for (size_t i = 0; i < samples; ++i) {
        if (transitions[i].action >= action_count || !isfinite(bellman_targets[i]))
            return G11R_RL_INVALID;
    }
    for (size_t j = 0; j < samples * action_count; ++j)
        if (!isfinite(current_scores[j])) return G11R_RL_INVALID;
    memcpy(full_targets, current_scores, samples * action_count * sizeof(double));
    for (size_t i = 0; i < samples; ++i)
        full_targets[i * action_count + transitions[i].action] = bellman_targets[i];
    return G11R_RL_OK;
}

g11r_rl_status g11r_rl_select_action(
    const double *scores, const unsigned char *allowed, size_t action_count,
    double epsilon, g11r_rl_rng *rng, size_t *action) {
    if (!scores || !action || !rng || action_count == 0 ||
        rng->state == 0 || rng->state >= 2147483647u ||
        !isfinite(epsilon) || epsilon < 0 || epsilon > 1) return G11R_RL_INVALID;
    size_t count = 0, best_index = 0;
    double best = -INFINITY;
    for (size_t a = 0; a < action_count; ++a) {
        if (allowed && !allowed[a]) continue;
        if (!isfinite(scores[a])) return G11R_RL_INVALID;
        if (count == 0 || scores[a] > best) { best = scores[a]; best_index = a; }
        count++;
    }
    if (!count) return G11R_RL_INVALID;
    size_t selected = best_index;
    if (random01(rng) < epsilon) {
        size_t rank = (size_t)(random01(rng) * (double)count);
        if (rank == count) rank--;
        for (size_t a = 0; a < action_count; ++a) {
            if (!allowed || allowed[a]) {
                if (rank == 0) { selected = a; break; }
                rank--;
            }
        }
    }
    *action = selected;
    return G11R_RL_OK;
}
