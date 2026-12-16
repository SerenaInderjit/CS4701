# Orchestrate analysis and write outputs.

run_all <- function(project_root = NULL, analysis_dir = "analysis") {
  inp <- load_inputs(project_root, analysis_dir = analysis_dir)
  episodes <- inp$episodes; training <- inp$training; paths <- inp$paths
  baseline <- run_baseline_policy_comparison(episodes)
  mode_compare <- run_greedy_vs_sampled(episodes)
  ppo_dqn <- run_ppo_vs_dqn(episodes)
  trend <- run_training_trend(training)
  reward_dist <- run_reward_distance_relationships(episodes)
  loss_dist <- run_loss_distance_relationships(training)

  # simple per-level distance models: distance ~ policy
  # restrict to best PPO and best DQN (by mean distance) + random per level
  per_level <- list()
  for (lv in sort(unique(as.character(episodes$level)))) {
    dat <- episodes %>% filter(level == lv)
    dat$policy_base <- base_policy(dat$policy)
    dat <- dat %>% filter(is_stochastic(policy, deterministic))
    dat <- dat %>% filter(policy_base == 'random' | grepl('^ppo', policy_base) | grepl('^dqn', policy_base))
    if (nrow(dat) == 0) next
    # pick best policy per family by mean distance
    means <- aggregate(distance ~ policy + policy_base, data=dat, FUN=mean, na.rm=TRUE)
    means$family <- ifelse(means$policy_base == 'random', 'random',
                    ifelse(grepl('^ppo', means$policy_base), 'ppo', 'dqn'))
    keep <- c()
    if (any(means$family == 'random')) keep <- c(keep, means$policy[means$family=='random'][1])
    for (fam in c('ppo','dqn')) {
      m <- means[means$family == fam, , drop=FALSE]
      if (nrow(m) > 0) keep <- c(keep, m$policy[which.max(m$distance)])
    }
    dat <- dat[dat$policy %in% keep, , drop=FALSE]
    if (nrow(dat) == 0 || length(unique(dat$policy)) < 2) next
    dat$policy <- ordered_policy_factor(as.character(dat$policy), reference = if (any(grepl('^random', keep))) keep[grepl('^random', keep)][1] else keep[1])
    fit <- stats::lm(distance ~ policy, data=dat)
    per_level[[lv]] <- list(level=lv, n=nrow(dat), policies=keep, fit=fit)
  }

  # tables
  write_csv_table(baseline$rates, file.path(paths$tables_dir, 'level1-1_completion_rates.csv'))
  write_csv_table(baseline$contrasts, file.path(paths$tables_dir, 'level1-1_policy_contrasts.csv'))
  greedy_desc <- data.frame(policy=mode_compare$greedy$policy, n=mode_compare$greedy$n, successes=mode_compare$greedy$successes,
    completion_rate=mode_compare$greedy$completion_rate, ci_low=mode_compare$greedy$ci_low, ci_high=mode_compare$greedy$ci_high,
    ci_method=mode_compare$greedy$ci_method, mean_distance=mode_compare$greedy$mean_distance, sd_distance=mode_compare$greedy$sd_distance,
    warning=mode_compare$warning, stringsAsFactors=FALSE)
  write_csv_table(greedy_desc, file.path(paths$tables_dir, 'greedy_vs_sampled_descriptive.csv'))
  write_csv_table(mode_compare$sampled_failures, file.path(paths$tables_dir, 'sampled_failure_distances.csv'))
  if (ppo_dqn$status == 'active') {
    write_csv_table(ppo_dqn$contrasts, file.path(paths$tables_dir, 'ppo_vs_dqn_contrasts.csv'))
    if (!is.null(ppo_dqn$distance_test)) write_csv_table(ppo_dqn$distance_test, file.path(paths$tables_dir, 'ppo_vs_dqn_distance_test.csv'))
  }
  # per-level distance model coefficients (simple lm summaries captured in model_summaries.txt)
  per_level_rows <- list()
  for (lv in names(per_level)) {
    s <- as.data.frame(summary(per_level[[lv]]$fit)$coefficients)
    s$term <- rownames(s); s$level <- lv
    per_level_rows[[length(per_level_rows)+1]] <- s
  }
  if (length(per_level_rows) > 0) {
    out <- do.call(rbind, per_level_rows)
    rownames(out) <- NULL
    write_csv_table(out, file.path(paths$tables_dir, 'per_level_distance_lm.csv'))
  }
  write_csv_table(trend$binned, file.path(paths$tables_dir, 'ppo_training_distance_binned.csv'))
  if (!is.null(trend$loss_summary) && nrow(trend$loss_summary) > 0) write_csv_table(trend$loss_summary, file.path(paths$tables_dir, 'training_loss_summary.csv'))
  if (nrow(reward_dist$table) > 0) write_csv_table(reward_dist$table, file.path(paths$tables_dir, 'reward_distance_relationship.csv'))
  if (nrow(loss_dist$table) > 0) write_csv_table(loss_dist$table, file.path(paths$tables_dir, 'loss_distance_relationship.csv'))

  # plots (clean, distance-focused; exclude always_right/zero but keep ppo/random/greedy)
  plot_eps <- episodes %>% mutate(base = base_policy(policy)) %>% filter(!(base %in% c('always_right','zero')))
  plot_rates <- completion_rates_table(plot_eps)
  save_plot(plot_distance_by_level(plot_rates), file.path(paths$plots_dir, 'distance_by_level.png'))
  dist_dat <- plot_eps %>% mutate(level = as.character(level))
  save_plot(plot_distance_boxplot(dist_dat, facet_by_level = TRUE), file.path(paths$plots_dir, 'distance_boxplot.png'))
  save_plot(plot_training_distance(trend$binned), file.path(paths$plots_dir, 'training_distance.png'))
  save_plot(plot_training_loss(training), file.path(paths$plots_dir, 'training_loss_curves.png'), width=10, height=7)

  results <- list(level1_policy_vs_baseline=baseline, greedy_vs_sampled=mode_compare, ppo_vs_dqn=ppo_dqn, per_level_distance=per_level, ppo_training_trend=trend,
                  reward_distance=reward_dist, loss_distance=loss_dist)
  # drop non-serializable model objects before JSON export
  drop_fits <- function(x) {
    if (is.list(x)) {
      x <- x[!names(x) %in% c('logistic_fit','distance_fit','distance_vcov_hc1','fit','vcov')]
      return(lapply(x, drop_fits))
    }
    x
  }
  jsonlite::write_json(drop_fits(results), file.path(paths$results_dir, 'analysis_results.json'), auto_unbox=TRUE, null='null', digits=NA, pretty=TRUE)
  jsonlite::write_json(build_provenance(paths), file.path(paths$results_dir, 'provenance.json'), auto_unbox=TRUE, pretty=TRUE)

  # model summaries (R summary(model) output)

  if (ppo_dqn$status == 'active') {
    cat('\n=== PPO vs DQN distance OLS (level 1-1) ===\n')
    print(summary(ppo_dqn$distance_fit))
    cat('\n--- HC1 robust coefficients (used for inference) ---\n')
    print(lmtest::coeftest(ppo_dqn$distance_fit, vcov. = ppo_dqn$distance_vcov_hc1))
    cat('\n=== PPO vs DQN distance Welch t-test ===\n')
    ppo_dist <- baseline$data$distance[baseline$data$policy == 'ppo_sampled']
    dqn_policy <- ppo_dqn$policies[ppo_dqn$policies != 'ppo_sampled'][1]
    dqn_dist <- baseline$data$distance[baseline$data$policy == dqn_policy]
    print(stats::t.test(ppo_dist, dqn_dist, alternative='two.sided', var.equal=FALSE))
    cat('\n=== PPO vs DQN distance Wilcoxon rank-sum ===\n')
    print(suppressWarnings(stats::wilcox.test(ppo_dist, dqn_dist, alternative='two.sided', conf.int=TRUE, exact=FALSE)))
  }

  for (lv in names(per_level)) {
    cat(sprintf('\n=== Level %s distance OLS: distance ~ policy ===\n', lv))
    print(summary(per_level[[lv]]$fit))
  }

  cat('\n=== PPO training distance trend (binned OLS): bin_mean_distance ~ bin ===\n')
  print(summary(trend$distance_model$fit))

  for (lv in sort(unique(as.character(episodes$level)))) {
    dat <- episodes %>% filter(level == lv)
    dat$policy_base <- base_policy(dat$policy)
    dat <- dat %>% filter(is_stochastic(policy, deterministic))
    if (nrow(dat) == 0) next
    means <- aggregate(distance ~ policy + policy_base, data=dat, FUN=mean, na.rm=TRUE)
    means$family <- ifelse(grepl('^ppo', means$policy_base), 'ppo', ifelse(grepl('^dqn', means$policy_base), 'dqn', 'other'))
    keep <- c()
    for (fam in c('ppo','dqn')) { m <- means[means$family==fam,,drop=FALSE]; if(nrow(m)>0) keep <- c(keep, m$policy[which.max(m$distance)]) }
    dd <- dat[dat$policy %in% keep, , drop=FALSE]
    if (length(unique(dd$policy)) < 2) next
    dd$policy <- ordered_policy_factor(as.character(dd$policy), reference = keep[grepl('dqn', keep)][1])
    cat(sprintf('\n=== Level %s PPO vs DQN distance OLS: distance ~ policy (ref=DQN best) ===\n', lv))
    print(summary(stats::lm(distance ~ policy, data=dd)))
    cat(sprintf('\n=== Level %s PPO vs DQN reward OLS: reward ~ policy (ref=DQN best) ===\n', lv))
    print(summary(stats::lm(reward ~ policy, data=dd)))
  }

  for (nm in names(reward_dist$fits)) {
    x <- reward_dist$fits[[nm]]
    cat(sprintf('\n=== Reward-distance relationship (episode level): distance ~ reward | level %s | %s ===\n', x$level, x$policy))
    print(summary(x$fit))
  }

  for (nm in names(loss_dist$fits)) {
    x <- loss_dist$fits[[nm]]
    cat(sprintf('\n=== Loss-distance relationship (training level): mean_distance ~ %s | %s (%s) ===\n', x$predictor, x$run_id, x$algorithm))
    print(summary(x$fit))
  }

  invisible(results)
}
