# Plotting and table helpers.
summarise_failures <- function(dat) {
  distances <- dat$distance
  if (length(distances) == 0) {
    return(data.frame(
      subset = "ppo_sampled_noncompleting", n = 0L,
      mean = NA_real_, median = NA_real_, q1 = NA_real_, q3 = NA_real_,
      sd = NA_real_, min = NA_real_, max = NA_real_,
      stringsAsFactors = FALSE
    ))
  }
  qs <- stats::quantile(distances, probs = c(0.25, 0.75), na.rm = TRUE, names = FALSE)
  data.frame(
    subset = "ppo_sampled_noncompleting",
    n = length(distances),
    mean = mean(distances, na.rm = TRUE),
    median = stats::median(distances, na.rm = TRUE),
    q1 = qs[1],
    q3 = qs[2],
    sd = if (length(distances) < 2) NA_real_ else stats::sd(distances, na.rm = TRUE),
    min = min(distances, na.rm = TRUE),
    max = max(distances, na.rm = TRUE),
    stringsAsFactors = FALSE
  )
}

slope_summary <- function(tidy_df, glance_df, per_1000_multiplier = 20) {
  slope_row <- tidy_df[tidy_df$term == "bin", , drop = FALSE]
  if (nrow(slope_row) != 1) {
    stop("Slope term 'bin' not found in tidy model output", call. = FALSE)
  }
  data.frame(
    term = slope_row$term,
    slope_per_bin = slope_row$estimate,
    std_error = slope_row$std.error,
    statistic = slope_row$statistic,
    p_value = slope_row$p.value,
    conf_low_per_bin = slope_row$conf.low,
    conf_high_per_bin = slope_row$conf.high,
    slope_per_1000_updates = slope_row$estimate * per_1000_multiplier,
    conf_low_per_1000_updates = slope_row$conf.low * per_1000_multiplier,
    conf_high_per_1000_updates = slope_row$conf.high * per_1000_multiplier,
    r_squared = glance_df$r.squared[1],
    stringsAsFactors = FALSE
  )
}

write_csv_table <- function(df, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  utils::write.csv(df, path, row.names = FALSE)
  invisible(path)
}

# ---------------------------------------------------------------------------
# Plots (ggplot2, PNG, 300 dpi, 7 x 4.5 in)
# ---------------------------------------------------------------------------

save_plot <- function(plot, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  ggplot2::ggsave(path, plot = plot, width = 7, height = 4.5, dpi = 300, bg = "white")
  invisible(path)
}

plot_completion_forest <- function(rates, facet_by_level = FALSE) {
  rates$policy <- factor(rates$policy, levels = preferred_policy_order(rates$policy))
  p <- ggplot2::ggplot(rates, ggplot2::aes(x = completion_rate, y = policy)) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = ci_low, xmax = ci_high),
                           orientation = "y", width = 0.2) +
    ggplot2::geom_point(size = 2.5) +
    ggplot2::scale_x_continuous(limits = c(0, 1)) +
    ggplot2::labs(
      x = "Completion rate (Wilson 95% CI)",
      y = "Policy",
      title = "Completion rate by policy",
      subtitle = "Stochastic policies; error bars are Wilson 95% intervals"
    ) +
    ggplot2::theme_bw()
  if (isTRUE(facet_by_level)) {
    p <- p + ggplot2::facet_wrap(~level)
  }
  p
}

plot_distance_boxplot <- function(dat, facet_by_level = FALSE) {
  dat$policy <- factor(as.character(dat$policy),
                       levels = preferred_policy_order(unique(as.character(dat$policy))))
  p <- ggplot2::ggplot(dat, ggplot2::aes(x = policy, y = distance)) +
    ggplot2::geom_boxplot(outlier.alpha = 0.3) +
    ggplot2::geom_jitter(width = 0.15, alpha = 0.25, size = 0.8) +
    ggplot2::labs(
      x = "Policy",
      y = "Distance (max x position)",
      title = "Distance by policy",
      subtitle = "Stochastic policies only"
    ) +
    ggplot2::theme_bw()
  if (isTRUE(facet_by_level)) {
    p <- p + ggplot2::facet_wrap(~level)
  }
  p
}

plot_training_binned <- function(binned, distance_tidy) {
  slope_row <- distance_tidy[distance_tidy$term == "bin", , drop = FALSE]
  intercept_row <- distance_tidy[distance_tidy$term == "(Intercept)", , drop = FALSE]
  fitted_df <- binned
  fitted_df$fitted <- intercept_row$estimate[1] + slope_row$estimate[1] * fitted_df$bin
  ggplot2::ggplot(binned, ggplot2::aes(x = bin, y = bin_mean_distance)) +
    ggplot2::geom_line() +
    ggplot2::geom_point(size = 2) +
    ggplot2::geom_line(data = fitted_df, ggplot2::aes(x = bin, y = fitted),
                       linetype = "dashed", color = "firebrick") +
    ggplot2::labs(
      x = "Training bin (50 updates per bin, bin = floor((update - 1) / 50))",
      y = "Binned mean distance",
      title = "PPO training progress: mean distance",
      subtitle = "Points/line: bin means; dashed line: fitted lm(bin_mean_distance ~ bin)"
    ) +
    ggplot2::theme_bw()
}

plot_sampled_failures_hist <- function(failures) {
  if (nrow(failures) == 0) {
    return(ggplot2::ggplot() +
             ggplot2::annotate("text", x = 0.5, y = 0.5,
                               label = "No sampled failures") +
             ggplot2::xlim(0, 1) + ggplot2::ylim(0, 1) +
             ggplot2::labs(title = "PPO sampled failure distances",
                           x = "Distance", y = "Count") +
             ggplot2::theme_bw())
  }
  ggplot2::ggplot(failures, ggplot2::aes(x = distance)) +
    ggplot2::geom_histogram(bins = 15, fill = "steelblue", color = "white") +
    ggplot2::labs(
      x = "Distance (max x position)",
      y = "Count",
      title = "PPO sampled failure distances",
      subtitle = "Non-completing ppo_sampled episodes (level 1-1)"
    ) +
    ggplot2::theme_bw()
}
