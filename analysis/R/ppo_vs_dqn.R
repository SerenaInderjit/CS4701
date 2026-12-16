# PPO vs DQN comparison (active only when DQN episodes exist).
run_ppo_vs_dqn <- function(episodes, comparison_level='1-1') {
  dqn_eps <- episodes %>% filter(level==comparison_level, is_stochastic(policy, deterministic), grepl('^dqn_eps', policy)) %>% pull(policy) %>% unique() %>% sort()
  dqn_policy <- if (length(dqn_eps)>0) dqn_eps[1] else NA_character_
  has_ppo <- any(episodes$policy=='ppo_sampled' & episodes$level==comparison_level)
  if (is.na(dqn_policy) || !has_ppo) {
    return(list(status='pending_data', reason='No DQN stochastic episodes (or no ppo_sampled) for comparison level; skipping PPO-vs-DQN contrasts.', level=comparison_level))
  }
  dat <- episodes %>% filter(level==comparison_level, policy %in% c('ppo_sampled', dqn_policy)) %>% mutate(completion=as.logical(completion))
  dat$policy <- ordered_policy_factor(dat$policy, reference=dqn_policy)
  dist_fit <- fit_distance_robust(dat)
  contrasts <- build_distance_contrasts(dist_fit, dat, reference=dqn_policy)
  contrasts <- contrasts %>% filter(contrast == paste0('ppo_sampled_vs_', dqn_policy))

  # Distance-focused hypothesis test (PPO sampled vs DQN epsilon-greedy, level 1-1)
  ppo_dist <- dat$distance[dat$policy == 'ppo_sampled']
  dqn_dist <- dat$distance[dat$policy == dqn_policy]
  welch <- stats::t.test(ppo_dist, dqn_dist, alternative='two.sided', var.equal=FALSE)
  wilcox <- suppressWarnings(stats::wilcox.test(ppo_dist, dqn_dist, alternative='two.sided', conf.int=TRUE, exact=FALSE))
  distance_test <- data.frame(
    comparison=paste0('ppo_sampled_vs_', dqn_policy),
    level=comparison_level,
    n_ppo=length(ppo_dist), n_dqn=length(dqn_dist),
    mean_ppo=mean(ppo_dist), mean_dqn=mean(dqn_dist),
    mean_diff=mean(ppo_dist)-mean(dqn_dist),
    welch_t=unname(welch$statistic), welch_df=unname(welch$parameter),
    welch_p=welch$p.value, welch_ci_low=welch$conf.int[1], welch_ci_high=welch$conf.int[2],
    wilcox_w=unname(wilcox$statistic), wilcox_p=wilcox$p.value,
    stringsAsFactors=FALSE
  )
  list(status='active', level=comparison_level, policies=c('ppo_sampled', dqn_policy), distance_model_hc1=dist_fit$tidy, contrasts=contrasts, distance_test=distance_test,
       distance_fit=dist_fit$model, distance_vcov_hc1=dist_fit$vcov)
}
