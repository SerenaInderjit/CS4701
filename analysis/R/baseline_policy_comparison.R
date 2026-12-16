# Baseline comparison: does PPO beat baselines on level 1-1 (stochastic policies)?
run_baseline_policy_comparison <- function(episodes) {
  level_data <- episodes %>% filter(level == "1-1") %>% mutate(completion = as.logical(completion))
  stochastic <- level_data %>% filter(is_stochastic(policy, deterministic))
  rates <- completion_rates_table(stochastic)
  assert_true("random" %in% stochastic$policy, "Baseline comparison requires random policy rows in 1-1 episodes")
  assert_true("ppo_sampled" %in% stochastic$policy, "Baseline comparison requires ppo_sampled rows in 1-1 episodes")
  stochastic$policy <- ordered_policy_factor(stochastic$policy, reference="random")
  log_fit <- fit_logistic(stochastic)
  dist_fit <- fit_distance_robust(stochastic)
  contrasts <- build_planned_contrasts(log_fit, dist_fit, stochastic, reference="random")
  list(data=stochastic, rates=rates, logistic_model=log_fit$tidy, distance_model_hc1=dist_fit$tidy, contrasts=contrasts)
}
