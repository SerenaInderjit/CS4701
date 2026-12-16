# Orchestrate analysis and write outputs.

run_all <- function(project_root = NULL, analysis_dir = "analysis") {
  inp <- load_inputs(project_root, analysis_dir = analysis_dir)
  episodes <- inp$episodes; training <- inp$training; paths <- inp$paths
  baseline <- run_baseline_policy_comparison(episodes)
  mode_compare <- run_greedy_vs_sampled(episodes)
  ppo_dqn <- run_ppo_vs_dqn(episodes)
  by_level <- run_policy_by_level(episodes)
  trend <- run_training_trend(training)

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
  if (by_level$status == 'active') { write_csv_table(by_level$rates, file.path(paths$tables_dir, 'policy_by_level_completion_rates.csv')); write_csv_table(by_level$logistic_model, file.path(paths$tables_dir, 'policy_by_level_completion_logistic.csv')); write_csv_table(by_level$distance_model_hc1, file.path(paths$tables_dir, 'policy_by_level_distance_ols_hc1.csv')) }
  write_csv_table(trend$binned, file.path(paths$tables_dir, 'ppo_training_distance_binned.csv'))
  if (!is.null(trend$loss_summary) && nrow(trend$loss_summary) > 0) write_csv_table(trend$loss_summary, file.path(paths$tables_dir, 'training_loss_summary.csv'))

  # plots (clean, distance-focused; exclude always_right/zero but keep ppo/random/greedy)
  plot_eps <- episodes %>% mutate(base = base_policy(policy)) %>% filter(!(base %in% c('always_right','zero')))
  plot_rates <- completion_rates_table(plot_eps)
  save_plot(plot_distance_by_level(plot_rates), file.path(paths$plots_dir, 'distance_by_level.png'))
  dist_dat <- plot_eps %>% mutate(level = as.character(level))
  save_plot(plot_distance_boxplot(dist_dat, facet_by_level = (by_level$status=='active')), file.path(paths$plots_dir, 'distance_boxplot.png'))
  save_plot(plot_training_distance(trend$binned), file.path(paths$plots_dir, 'training_distance.png'))
  save_plot(plot_training_loss(training), file.path(paths$plots_dir, 'training_loss_curves.png'), width=10, height=7)

  results <- list(level1_policy_vs_baseline=baseline, greedy_vs_sampled=mode_compare, ppo_vs_dqn=ppo_dqn, policy_by_level=by_level, ppo_training_trend=trend)
  jsonlite::write_json(results, file.path(paths$results_dir, 'analysis_results.json'), auto_unbox=TRUE, null='null', digits=NA, pretty=TRUE)
  jsonlite::write_json(build_provenance(paths), file.path(paths$results_dir, 'provenance.json'), auto_unbox=TRUE, pretty=TRUE)

  # console headlines
  cat('\n=== Level 1-1 completion rates (stochastic policies) ===\n'); print(baseline$rates[, c('policy','level','n','successes','completion_rate','ci_low','ci_high')])
  cat('\n=== Level 1-1 policy contrasts (Holm-adjusted) ===\n'); print(baseline$contrasts[, c('contrast','model','estimate','conf_low','conf_high','p_value','p_adj_holm')])
  cat('\n=== PPO sampled vs greedy (descriptive) ===\n'); cat(sprintf('sampled: %.3f [% .3f, %.3f] n=%d; greedy: %.3f [% .3f, %.3f] n=%d (descriptive)\n', mode_compare$sampled$completion_rate,mode_compare$sampled$ci_low,mode_compare$sampled$ci_high,mode_compare$sampled$n,mode_compare$greedy$completion_rate,mode_compare$greedy$ci_low,mode_compare$greedy$ci_high,mode_compare$greedy$n))
  cat(sprintf('sampled failures: n=%d mean=%.1f median=%.1f\n', mode_compare$sampled_failures$n, mode_compare$sampled_failures$mean, mode_compare$sampled_failures$median))
  cat('\n=== PPO training distance trend (binned OLS, descriptive) ===\n'); cat(sprintf('distance slope: %.4f /50-update-bin = %.2f per 1000 updates (95%% CI [%.2f, %.2f]), p=%.3g, R2=%.3f\n', trend$distance_model$slope$slope_per_bin, trend$distance_model$slope$slope_per_1000_updates, trend$distance_model$slope$conf_low_per_1000, trend$distance_model$slope$conf_high_per_1000, trend$distance_model$slope$p_value, trend$distance_model$slope$r_squared))
  if (ppo_dqn$status == 'active' && !is.null(ppo_dqn$distance_test)) {
    dt <- ppo_dqn$distance_test
    cat('\n=== PPO vs DQN distance hypothesis test (level 1-1) ===\n')
    cat(sprintf('Mean distance: PPO=%.2f (n=%d), DQN=%.2f (n=%d), diff=%.2f\n', dt$mean_ppo, dt$n_ppo, dt$mean_dqn, dt$n_dqn, dt$mean_diff))
    cat(sprintf('Welch t-test: t=%.3f, df=%.2f, p=%.4g, 95%% CI [%.2f, %.2f]\n', dt$welch_t, dt$welch_df, dt$welch_p, dt$welch_ci_low, dt$welch_ci_high))
    cat(sprintf('Wilcoxon rank-sum: W=%.1f, p=%.4g\n', dt$wilcox_w, dt$wilcox_p))
  }
  if (!is.null(trend$loss_summary) && nrow(trend$loss_summary) > 0) {
    cat('\n=== Training loss summary (first/last 10% mean) ===\n')
    print(trend$loss_summary[, c('series','metric','x_start','x_end','first','last','mean')])
  }
  invisible(results)
}
