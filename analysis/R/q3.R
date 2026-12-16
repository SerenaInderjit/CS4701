# Q3: PPO vs DQN (active only when DQN episodes exist).
run_q3 <- function(episodes, q1_level='1-1') {
  dqn_eps <- episodes %>% filter(level==q1_level, is_stochastic(policy, deterministic), grepl('^dqn_eps', policy)) %>% pull(policy) %>% unique() %>% sort()
  dqn_policy <- choose_dqn_eps_policy(dqn_eps)
  has_ppo <- any(episodes$policy=='ppo_sampled' & episodes$level==q1_level)
  if (length(dqn_eps)==0 || is.null(dqn_policy) || !has_ppo) {
    return(list(status='pending_data', reason='No stochastic dqn_eps* policy paired with ppo_sampled on level 1-1.'))
  }
  dat <- episodes %>% filter(level==q1_level, policy %in% c('ppo_sampled', dqn_policy)) %>% mutate(completion=as.logical(completion))
  dat$policy <- factor(dat$policy, levels=c('ppo_sampled', dqn_policy))
  log_fit <- fit_logistic(dat); dist_fit <- fit_distance_robust(dat)
  rows <- list(); add <- function(model,outcome,scale,res) rows[[length(rows)+1]] <<- data.frame(contrast=paste0('ppo_sampled_vs_',dqn_policy), group_a='ppo_sampled', group_b=dqn_policy, model=model, outcome=outcome, scale=scale, estimate=res$estimate, std_error=res$std_error, statistic=res$statistic, p_value=res$p_value, conf_low=res$conf_low, conf_high=res$conf_high, stringsAsFactors=FALSE)
  add('completion_logistic','completion','log_odds', model_contrast(log_fit$model, stats::vcov(log_fit$model),'ppo_sampled',dqn_policy,'ppo_sampled'))
  add('completion_risk_diff','completion','risk_difference', risk_difference_contrast(dat,'ppo_sampled',dqn_policy))
  add('distance_ols_hc1','distance','distance', model_contrast(dist_fit$model, dist_fit$vcov,'ppo_sampled',dqn_policy,'ppo_sampled', dist='t'))
  contrasts <- do.call(rbind, rows); contrasts$p_adj_holm <- stats::p.adjust(contrasts$p_value, method='holm')
  list(status='active', level=q1_level, policies=c('ppo_sampled', dqn_policy), logistic_model=log_fit$tidy, distance_model_hc1=dist_fit$tidy, contrasts=contrasts)
}
