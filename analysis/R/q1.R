# Q1: does PPO beat baselines on 1-1 (stochastic policies)?
run_q1 <- function(episodes) {
  q1_data <- episodes %>% filter(level == "1-1") %>% mutate(completion = as.logical(completion))
  stochastic <- q1_data %>% filter(is_stochastic(policy, deterministic))
  stochastic$policy <- as.character(stochastic$policy)
  assert_true("random" %in% stochastic$policy, "Q1 requires random policy rows in 1-1 episodes")
  assert_true("ppo_sampled" %in% stochastic$policy, "Q1 requires ppo_sampled rows in 1-1 episodes")
  dqn_policy <- choose_dqn_eps_policy(stochastic$policy)
  logistic_policies <- c("random", "ppo_sampled", if (!is.null(dqn_policy)) dqn_policy else character(0))
  logistic_data <- stochastic %>% filter(policy %in% logistic_policies)
  logistic_data$policy <- ordered_policy_factor(logistic_data$policy, reference = "random")
  levels_present <- levels(logistic_data$policy)
  logistic_fit <- fit_logistic(logistic_data)
  distance_fit <- fit_distance_robust(logistic_data)
  contrasts <- build_planned_contrasts(logistic_fit, distance_fit, logistic_data, reference = "random")
  separation <- any(logistic_data %>% group_by(policy) %>% summarise(n=n(),s=sum(completion)) %>% mutate(r=s/n) %>% pull(r) %in% c(0,1))
  rates <- completion_rates_table(stochastic)
  list(status='ok', level='1-1', reference='random', stochastic_policies=levels_present, dqn_eps_policy=dqn_policy,
       n_stochastic=nrow(stochastic), n_model_rows=nrow(logistic_data), rates=rates,
       completion_logistic=list(tidy=logistic_fit$tidy, separation_warning=separation),
       distance_ols_hc1=list(tidy=distance_fit$tidy), contrasts=contrasts,
       caveat='If a reference group has 0% or 100% completion, logistic Wald contrasts are unstable; prefer risk_difference and HC1 distance rows.')
}
