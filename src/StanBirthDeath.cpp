#include "StanBirthDeath.h"

// Propose and accept/reject one birth or death step for tree.
// Returns true if the proposal was accepted.
bool BirthDeathStep(StanTree& tree, CutpointMatrix& cutpoints,
                    DataInfo& data_info, PriorInfo& prior_info,
                    double sigma,
                    std::vector<size_t>& variable_split_counts,
                    std::vector<double>& split_probabilities,
                    bool use_augmentation, Random& random)
{
  // Collect splittable leaves and compute the birth probability.
  std::vector<StanTree*> splittable_leaves;
  double prob_birth = GetBirthProbability(tree, cutpoints, prior_info,
                                          splittable_leaves);

  if (random.uniform() < prob_birth) {
    // ----------------------------------------------------------------
    // Birth proposal
    // ----------------------------------------------------------------
    StanTree* target_leaf        = nullptr;
    size_t    split_var          = 0;
    size_t    cut_val            = 0;
    double    log_proposal_ratio = 0.0;

    BirthProposal(tree, cutpoints, prior_info, splittable_leaves, prob_birth,
                  target_leaf, split_var, cut_val, log_proposal_ratio,
                  variable_split_counts, split_probabilities,
                  use_augmentation, random);

    // Weighted sufficient statistics for the proposed left and right children.
    size_t left_count = 0, right_count = 0;
    double left_w_sum  = 0.0, right_w_sum = 0.0;
    double left_wr_sum = 0.0, right_wr_sum = 0.0;
    GetSufficientStatistics(tree, target_leaf, split_var, cut_val,
                            cutpoints, data_info,
                            left_count,  left_w_sum,  left_wr_sum,
                            right_count, right_w_sum, right_wr_sum);

    // Compute the log Metropolis acceptance probability.
    double log_alpha    = 0.0;
    double accept_prob  = 0.0;
    if ((left_count >= 5) && (right_count >= 5)) {
      double log_lik_left   = LogLikelihood(left_w_sum,  left_wr_sum,
                                            sigma, prior_info.eta);
      double log_lik_right  = LogLikelihood(right_w_sum, right_wr_sum,
                                            sigma, prior_info.eta);
      double log_lik_parent = LogLikelihood(left_w_sum + right_w_sum,
                                            left_wr_sum + right_wr_sum,
                                            sigma, prior_info.eta);
      accept_prob = 1.0;
      log_alpha   = std::log(log_proposal_ratio)
                    + (log_lik_left + log_lik_right - log_lik_parent)
                    + std::log(sigma);
      log_alpha   = std::min(0.0, log_alpha);
    }

    // Accept or reject.
    bool accepted = (accept_prob > 0.0) &&
                    (std::log(random.uniform()) < log_alpha);
    if (accepted) {
      double left_mean  = DrawLeafMean(left_w_sum,  left_wr_sum,
                                       prior_info.eta, sigma, random);
      double right_mean = DrawLeafMean(right_w_sum, right_wr_sum,
                                       prior_info.eta, sigma, random);
      tree.BirthAtNode(target_leaf, split_var, cut_val, left_mean, right_mean);
      variable_split_counts[split_var]++;
      return true;
    } else {
      return false;
    }

  } else {
    // ----------------------------------------------------------------
    // Death proposal
    // ----------------------------------------------------------------
    // A stump only gets here when it cannot split (no cutpoints on any
    // variable, prob_birth = 0).  It has no nog node to prune, so the move
    // is a null move.  Without this check nog_nodes[0] reads an empty vector.
    if (tree.TreeSize() == 1) return false;

    StanTree* nog_node           = nullptr;
    double    log_proposal_ratio = 0.0;

    DeathProposal(tree, cutpoints, prior_info, splittable_leaves, prob_birth,
                  nog_node, log_proposal_ratio, random);

    // Weighted sufficient statistics for the two leaf children of the nog
    // node.
    size_t left_count = 0, right_count = 0;
    double left_w_sum  = 0.0, right_w_sum = 0.0;
    double left_wr_sum = 0.0, right_wr_sum = 0.0;
    GetSufficientStatistics(tree, nog_node->GetLeft(), nog_node->GetRight(),
                            cutpoints, data_info,
                            left_count,  left_w_sum,  left_wr_sum,
                            right_count, right_w_sum, right_wr_sum);

    // Compute the log Metropolis acceptance probability.
    double log_lik_left   = LogLikelihood(left_w_sum,  left_wr_sum,
                                          sigma, prior_info.eta);
    double log_lik_right  = LogLikelihood(right_w_sum, right_wr_sum,
                                          sigma, prior_info.eta);
    double log_lik_parent = LogLikelihood(left_w_sum + right_w_sum,
                                          left_wr_sum + right_wr_sum,
                                          sigma, prior_info.eta);

    double log_alpha = std::log(log_proposal_ratio)
                       + (log_lik_parent - log_lik_left - log_lik_right)
                       - std::log(sigma);
    log_alpha = std::min(0.0, log_alpha);

    // Accept or reject.
    if (std::log(random.uniform()) < log_alpha) {
      double parent_mean = DrawLeafMean(left_w_sum + right_w_sum,
                                        left_wr_sum + right_wr_sum,
                                        prior_info.eta, sigma, random);
      variable_split_counts[nog_node->GetSplitVar()]--;
      tree.DeathAtNode(nog_node, parent_mean);
      return true;
    } else {
      return false;
    }
  }
}
