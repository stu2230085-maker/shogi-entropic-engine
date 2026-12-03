#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi::math {

/// Default exploration temperature cooling parameters (docs/math_spec.md Section 4.1).
inline constexpr double kDefaultTau0 = 0.25;
inline constexpr double kDefaultN0 = 16.0;

/// Default First Play Urgency reduction coefficient.
inline constexpr double kDefaultCFpu = 0.25;

/// Result of a KL-regularized variational free energy backup at a node.
struct VariationalBackupResult {
    double free_energy = 0.0;    ///< V_tau(s)
    std::vector<double> policy;  ///< Optimal regularized policy pi*(a | s)
};

/// Exploration temperature cooling schedule:
///   tau(N_s) = tau0 / sqrt(1 + N_s / N_0)
/// Throws std::invalid_argument if visit_count < 0, tau0 <= 0, n0 <= 0, or any argument is non-finite.
[[nodiscard]] double exploration_temperature(
    double visit_count,
    double tau0 = kDefaultTau0,
    double n0 = kDefaultN0);

/// First Play Urgency (FPU) value for unvisited actions:
///   Q_fpu(s) = v_leaf(s) - c_fpu * sqrt(visited_prior_sum)
/// Throws std::invalid_argument if arguments are non-finite or visited_prior_sum < 0 or c_fpu < 0.
[[nodiscard]] double compute_fpu(
    double v_leaf,
    double visited_prior_sum,
    double c_fpu = kDefaultCFpu);

/// Convenience overload computing visited_prior_sum = sum_{b: N(s,b) > 0} p_theta(b | s).
[[nodiscard]] double compute_fpu(
    double v_leaf,
    const std::vector<double>& priors,
    const std::vector<std::uint32_t>& visit_counts,
    double c_fpu = kDefaultCFpu);

/// Zero-allocation KL-regularized variational free energy backup using Log-Sum-Exp over p_a > 0:
///   V_tau(s) = m + tau * ln( sum_{a: p_a > 0} (p_a / sum_p) * exp((Q_a - m) / tau) )
///   pi*(a | s) = p_a * exp((Q_a - m) / tau) / Z
/// where m = max_{a: p_a > 0} Q_a.
/// If out_policy is non-null, writes pi*(a | s) to out_policy[0..num_actions-1].
/// Throws std::invalid_argument on empty input, invalid priors/Q-values, or tau <= 0.
[[nodiscard]] double compute_variational_backup(
    const double* priors,
    const double* q_values,
    std::size_t num_actions,
    double tau,
    double* out_policy = nullptr);

/// Vector-returning overload of compute_variational_backup.
[[nodiscard]] VariationalBackupResult compute_variational_backup(
    const std::vector<double>& priors,
    const std::vector<double>& q_values,
    double tau);

/// Parallel MCTS action selection tracking the optimal regularized policy pi*:
///   a* = argmax_a  pi*(a | s) / (1 + N(s, a) + N_vloss(s, a))
/// virtual_losses may be nullptr (treated as 0 for all actions).
/// Throws std::invalid_argument if num_actions == 0 or required pointers are null.
[[nodiscard]] std::size_t select_action(
    const double* optimal_policy,
    const std::uint32_t* visit_counts,
    const std::uint32_t* virtual_losses,
    std::size_t num_actions);

/// Vector overload of select_action.
[[nodiscard]] std::size_t select_action(
    const std::vector<double>& optimal_policy,
    const std::vector<std::uint32_t>& visit_counts,
    const std::vector<std::uint32_t>& virtual_losses);

} // namespace shogi::math
