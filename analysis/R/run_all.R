# Orchestrate Q1-Q5 and write outputs.

run_all <- function(project_root = NULL) {
  validate_wilson_ci()
  inp <- load_inputs(project_root)
  episodes <- inp$episodes; training <- inp$training; paths <- inp$paths
  q1 <- run_q1(episodes)
  q2 <- run_q2(episodes)
  q3 <- run_q3(episodes)
  q4 <- run_q4(episodes)
  q5 <- run_q5(training)

  # tables
  write_csv_table(q1$rates, file.path(paths$tables_dir, 'q1_completion_rates.csv'))
  write_csv_table(q1$contrasts, file.path(paths$tables_dir, 'q1_contrasts.csv'))
  q2_greedy <- data.frame(policy=q2$greedy$policy, n=q2$greedy$n, successes=q2$greedy$successes,
    completion_rate=q2$greedy$completion_rate, ci_low=q2$greedy$ci_low, ci_high=q2$greedy$ci_high,
    ci_label=q2$greedy$ci_label, mean_distance=q2$greedy$mean_distance, sd_distance=q2$greedy$sd_distance,
    warning=q2$warning, stringsAsFactors=FALSE)
  write_csv_table(q2_greedy, file.path(paths$tables_dir, 'q2_greedy_descriptive.csv'))
  write_csv_table(q2$sampled_failures, file.path(paths$tables_dir, 'q2_sampled_failures.csv'))
  if (q3$status == 'active') write_csv_table(q3$contrasts, file.path(paths$tables_dir, 'q3_contrasts.csv'))
  if (q4$status == 'active') { write_csv_table(q4$rates, file.path(paths$tables_dir, 'q4_rates.csv')); write_csv_table(q4$logistic_model, file.path(paths$tables_dir, 'q4_logistic.csv')); write_csv_table(q4$distance_model_hc1, file.path(paths$tables_dir, 'q4_distance_hc1.csv')) }
  write_csv_table(q5$binned, file.path(paths$tables_dir, 'q5_binned_training.csv'))

  # plots
  rates_for_plot <- if (q4$status == 'active') q4$rates else q1$rates
  save_plot(plot_completion_forest(rates_for_plot, facet_by_level = (q4$status=='active')), file.path(paths$plots_dir, 'completion_forest.png'))
  dist_dat <- if (q4$status=='active') episodes %>% filter(is_stochastic(policy,deterministic)) %>% mutate(level=as.character(level)) else episodes %>% filter(level=='1-1', is_stochastic(policy, deterministic))
  save_plot(plot_distance_boxplot(dist_dat, facet_by_level = (q4$status=='active')), file.path(paths$plots_dir, 'distance_boxplot.png'))
  save_plot(plot_training_binned(q5$binned, q5$distance_model$tidy), file.path(paths$plots_dir, 'training_binned.png'))
  failures_11 <- episodes %>% filter(level=='1-1', policy=='ppo_sampled', !as.logical(completion))
  save_plot(plot_sampled_failures_hist(failures_11), file.path(paths$plots_dir, 'sampled_failures_hist.png'))

  results <- list(q1=q1, q2=q2, q3=q3, q4=q4, q5=q5)
  jsonlite::write_json(results, file.path(paths$results_dir, 'regression_results.json'), auto_unbox=TRUE, null='null', digits=NA, pretty=TRUE)
  jsonlite::write_json(build_provenance(paths), file.path(paths$results_dir, 'provenance.json'), auto_unbox=TRUE, pretty=TRUE)

  # console headlines
  cat('\n=== Q1 completion rates (1-1, stochastic) ===\n'); print(q1$rates[, c('policy','level','n','successes','completion_rate','ci_low','ci_high')])
  cat('\n=== Q1 key contrasts (Holm-adjusted) ===\n'); print(q1$contrasts[, c('contrast','model','estimate','conf_low','conf_high','p_value','p_adj_holm')])
  cat('\n=== Q2 sampled vs greedy (descriptive) ===\n'); cat(sprintf('sampled: %.3f [% .3f, %.3f] n=%d; greedy: %.3f [% .3f, %.3f] n=%d (descriptive)\n', q2$sampled$completion_rate,q2$sampled$ci_low,q2$sampled$ci_high,q2$sampled$n,q2$greedy$completion_rate,q2$greedy$ci_low,q2$greedy$ci_high,q2$greedy$n))
  cat(sprintf('sampled failures: n=%d mean=%.1f median=%.1f\n', q2$sampled_failures$n, q2$sampled_failures$mean, q2$sampled_failures$median))
  cat('\n=== Q5 PPO learning trend (binned OLS) ===\n'); cat(sprintf('distance slope: %.4f /50-update-bin = %.2f per 1000 updates (95%% CI [%.2f, %.2f]), p=%.3g, R2=%.3f\n', q5$distance_model$slope$slope_per_bin, q5$distance_model$slope$slope_per_1000_updates, q5$distance_model$slope$conf_low_per_1000, q5$distance_model$slope$conf_high_per_1000, q5$distance_model$slope$p_value, q5$distance_model$slope$r_squared))
  invisible(results)
}
