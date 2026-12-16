# Q4: generalization across levels (active when >1 level present).
run_q4 <- function(episodes, reference_policy='random') {
  levels_present <- sort(unique(as.character(episodes$level[!is.na(episodes$level)])))
  if (length(levels_present) <= 1) {
    return(list(status='pending_data', levels=levels_present, reason=paste0('Single level (', paste(levels_present, collapse=','), '); need >1 level for policy x level models.')))
  }
  dat <- episodes %>% filter(is_stochastic(policy, deterministic)) %>% mutate(completion=as.logical(completion), level=factor(as.character(level), levels=levels_present))
  dat$policy <- ordered_policy_factor(dat$policy, reference=reference_policy)
  rates <- completion_rates_table(dat)
  log_model <- suppressWarnings(stats::glm(completion ~ policy * level, data=dat, family=stats::binomial()))
  log_tidy <- suppressWarnings(suppressMessages(as.data.frame(broom::tidy(log_model, conf.int=TRUE))))
  dist_model <- stats::lm(distance ~ policy * level, data=dat)
  vc <- sandwich::vcovHC(dist_model, type='HC1'); ct <- lmtest::coeftest(dist_model, vc)
  crit <- stats::qt(0.975, df=stats::df.residual(dist_model))
  dist_tidy <- data.frame(term=rownames(ct), estimate=ct[,'Estimate'], std_error=ct[,'Std. Error'], statistic=ct[,'t value'], p_value=ct[,'Pr(>|t|)'], conf_low=ct[,'Estimate']-crit*ct[,'Std. Error'], conf_high=ct[,'Estimate']+crit*ct[,'Std. Error'], row.names=NULL, stringsAsFactors=FALSE)
  list(status='active', levels=levels_present, reference=reference_policy, rates=rates, logistic_model=log_tidy, distance_model_hc1=dist_tidy)
}
