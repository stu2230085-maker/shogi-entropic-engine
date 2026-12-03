#include "math/variational_mcts.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace shogi::math {

double exploration_temperature(double visit_count, double tau0, double n0) {
    if (!std::isfinite(visit_count) || visit_count < 0.0) {
        throw std::invalid_argument("visit_count must be finite and >= 0");
    }
    if (!std::isfinite(tau0) || !(tau0 > 0.0)) {
        throw std::invalid_argument("tau0 must be finite and > 0");
    }
    if (!std::isfinite(n0) || !(n0 > 0.0)) {
        throw std::invalid_argument("n0 must be finite and > 0");
    }
    return tau0 / std::sqrt(1.0 + visit_count / n0);
}

double compute_fpu(double v_leaf, double visited_prior_sum, double c_fpu) {
    if (!std::isfinite(v_leaf)) {
        throw std::invalid_argument("v_leaf must be finite");
    }
    if (!std::isfinite(visited_prior_sum) || visited_prior_sum < 0.0) {
        throw std::invalid_argument("visited_prior_sum must be finite and >= 0");
    }
    if (!std::isfinite(c_fpu) || c_fpu < 0.0) {
        throw std::invalid_argument("c_fpu must be finite and >= 0");
    }
    return v_leaf - c_fpu * std::sqrt(visited_prior_sum);
}

double compute_fpu(
    double v_leaf,
    const std::vector<double>& priors,
    const std::vector<std::uint32_t>& visit_counts,
    double c_fpu) {
    if (priors.size() != visit_counts.size()) {
        throw std::invalid_argument("priors and visit_counts must have the same size");
    }
    double visited_prior_sum = 0.0;
    for (std::size_t i = 0; i < priors.size(); ++i) {
        const double p = priors[i];
        if (!std::isfinite(p) || p < 0.0) {
            throw std::invalid_argument("priors must be finite and >= 0");
        }
        if (visit_counts[i] > 0u) {
            visited_prior_sum += p;
        }
    }
    return compute_fpu(v_leaf, visited_prior_sum, c_fpu);
}

double compute_variational_backup(
    const double* priors,
    const double* q_values,
    std::size_t num_actions,
    double tau,
    double* out_policy) {
    if (num_actions == 0u || priors == nullptr || q_values == nullptr) {
        throw std::invalid_argument("compute_variational_backup requires non-empty priors and q_values");
    }
    if (!std::isfinite(tau) || !(tau > 0.0)) {
        throw std::invalid_argument("tau must be finite and > 0");
    }

    double max_q = -std::numeric_limits<double>::infinity();
    double sum_p = 0.0;
    bool has_positive_prior = false;

    for (std::size_t i = 0; i < num_actions; ++i) {
        const double p = priors[i];
        const double q = q_values[i];
        if (!std::isfinite(p) || p < 0.0) {
            throw std::invalid_argument("priors must be finite and >= 0");
        }
        if (!std::isfinite(q)) {
            throw std::invalid_argument("q_values must be finite");
        }
        if (p > 0.0) {
            sum_p += p;
            if (!has_positive_prior || q > max_q) {
                max_q = q;
                has_positive_prior = true;
            }
        }
    }

    if (!has_positive_prior || !(sum_p > 0.0)) {
        throw std::invalid_argument("priors must have at least one positive entry");
    }

    const double inv_tau = 1.0 / tau;
    double sum_w = 0.0;
    for (std::size_t i = 0; i < num_actions; ++i) {
        const double p = priors[i];
        double w = 0.0;
        if (p > 0.0) {
            w = p * std::exp((q_values[i] - max_q) * inv_tau);
            sum_w += w;
        }
        if (out_policy != nullptr) {
            out_policy[i] = w;
        }
    }

    if (out_policy != nullptr) {
        const double inv_sum_w = 1.0 / sum_w;
        for (std::size_t i = 0; i < num_actions; ++i) {
            out_policy[i] *= inv_sum_w;
        }
    }

    return max_q + tau * std::log(sum_w / sum_p);
}

VariationalBackupResult compute_variational_backup(
    const std::vector<double>& priors,
    const std::vector<double>& q_values,
    double tau) {
    if (priors.size() != q_values.size()) {
        throw std::invalid_argument("priors and q_values must have the same size");
    }
    VariationalBackupResult result;
    result.policy.resize(priors.size(), 0.0);
    result.free_energy = compute_variational_backup(
        priors.data(), q_values.data(), priors.size(), tau, result.policy.data());
    return result;
}

std::size_t select_action(
    const double* optimal_policy,
    const std::uint32_t* visit_counts,
    const std::uint32_t* virtual_losses,
    std::size_t num_actions) {
    if (num_actions == 0u || optimal_policy == nullptr || visit_counts == nullptr) {
        throw std::invalid_argument("select_action requires non-empty policy and visit_counts");
    }

    std::size_t best_idx = 0u;
    double best_score = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < num_actions; ++i) {
        const double pi = optimal_policy[i];
        if (!std::isfinite(pi) || pi < 0.0) {
            throw std::invalid_argument("optimal_policy entries must be finite and >= 0");
        }
        const double vloss = (virtual_losses != nullptr) ? static_cast<double>(virtual_losses[i]) : 0.0;
        const double denom = 1.0 + static_cast<double>(visit_counts[i]) + vloss;
        const double score = pi / denom;
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    return best_idx;
}

std::size_t select_action(
    const std::vector<double>& optimal_policy,
    const std::vector<std::uint32_t>& visit_counts,
    const std::vector<std::uint32_t>& virtual_losses) {
    if (optimal_policy.size() != visit_counts.size() ||
        optimal_policy.size() != virtual_losses.size()) {
        throw std::invalid_argument("select_action vectors must have the same size");
    }
    return select_action(
        optimal_policy.data(), visit_counts.data(), virtual_losses.data(), optimal_policy.size());
}

} // namespace shogi::math
