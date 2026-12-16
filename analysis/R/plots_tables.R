# Plotting and table helpers.

base_policy <- function(policy) sub("_(1-[1-4])$", "", as.character(policy))

clean_policy_label <- function(policy) {
  p <- base_policy(policy)
  map <- c(ppo_sampled="PPO sampled (1-1 train)", ppo_greedy="PPO greedy",
           random="Random", zero="Zero", always_right="Always-right",
           dqn_eps005="DQN eps=0.05", dqn_greedy="DQN greedy")
  ifelse(p %in% names(map), map[p], p)
}

summarise_failures <- function(dat) {
  distances <- dat$distance
  if (length(distances) == 0) {
    return(data.frame(subset="ppo_sampled_noncompleting", n=0L, mean=NA_real_, median=NA_real_,
      q1=NA_real_, q3=NA_real_, sd=NA_real_, min=NA_real_, max=NA_real_, stringsAsFactors=FALSE))
  }
  qs <- stats::quantile(distances, probs=c(0.25,0.75), na.rm=TRUE, names=FALSE)
  data.frame(subset="ppo_sampled_noncompleting", n=length(distances), mean=mean(distances,na.rm=TRUE),
    median=stats::median(distances,na.rm=TRUE), q1=qs[1], q3=qs[2],
    sd=if(length(distances)<2) NA_real_ else stats::sd(distances,na.rm=TRUE),
    min=min(distances,na.rm=TRUE), max=max(distances,na.rm=TRUE), stringsAsFactors=FALSE)
}

slope_summary <- function(tidy_df, glance_df, per_1000_multiplier = 20) {
  slope_row <- tidy_df[tidy_df$term == "bin", , drop = FALSE]
  if (nrow(slope_row) != 1) stop("Slope term 'bin' not found", call.=FALSE)
  data.frame(term=slope_row$term, slope_per_bin=slope_row$estimate, std_error=slope_row$std.error,
    statistic=slope_row$statistic, p_value=slope_row$p.value,
    conf_low_per_bin=slope_row$conf.low, conf_high_per_bin=slope_row$conf.high,
    slope_per_1000_updates=slope_row$estimate*per_1000_multiplier,
    conf_low_per_1000_updates=slope_row$conf.low*per_1000_multiplier,
    conf_high_per_1000_updates=slope_row$conf.high*per_1000_multiplier,
    r_squared=glance_df$r.squared[1], stringsAsFactors=FALSE)
}

write_csv_table <- function(df, path) {
  dir.create(dirname(path), recursive=TRUE, showWarnings=FALSE)
  utils::write.csv(df, path, row.names=FALSE); invisible(path)
}

save_plot <- function(plot, path) {
  dir.create(dirname(path), recursive=TRUE, showWarnings=FALSE)
  ggplot2::ggsave(path, plot=plot, width=7, height=4.5, dpi=300, bg="white"); invisible(path)
}

plot_distance_by_level <- function(rates) {
  rates$policy_clean <- clean_policy_label(rates$policy)
  rates$level <- factor(rates$level, levels=c("1-1","1-2","1-3","1-4"))
  keep <- c("PPO sampled (1-1 train)","DQN eps=0.05","Random")
  rates <- rates[rates$policy_clean %in% keep, , drop=FALSE]
  rates$policy_clean <- factor(rates$policy_clean, levels=keep)
  ggplot2::ggplot(rates, ggplot2::aes(x=level, y=mean_distance, fill=policy_clean)) +
    ggplot2::geom_col(position=ggplot2::position_dodge(width=0.7), width=0.65) +
    ggplot2::labs(x="Level", y="Mean distance (max x)", fill="Policy",
      title="Generalization: 1-1-trained agents across World 1 levels",
      subtitle="Mean distance over 100 episodes per policy/level (stochastic policies)") +
    ggplot2::theme_bw()
}

plot_distance_boxplot <- function(dat, facet_by_level = FALSE) {
  dat$policy_clean <- clean_policy_label(dat$policy)
  keep <- c("PPO sampled (1-1 train)","DQN eps=0.05","Random")
  dat <- dat[dat$policy_clean %in% keep, , drop=FALSE]
  dat$policy_clean <- factor(dat$policy_clean, levels=keep)
  dat$level <- factor(dat$level, levels=c("1-1","1-2","1-3","1-4"))
  p <- ggplot2::ggplot(dat, ggplot2::aes(x=policy_clean, y=distance, fill=policy_clean)) +
    ggplot2::geom_boxplot(outlier.alpha=0.25, width=0.6, show.legend=FALSE) +
    ggplot2::labs(x=NULL, y="Distance (max x position)", title="Distance by policy") +
    ggplot2::theme_bw() + ggplot2::theme(axis.text.x=ggplot2::element_text(angle=15, hjust=1))
  if (isTRUE(facet_by_level)) p <- p + ggplot2::facet_wrap(~level, nrow=1)
  p
}

plot_training_distance <- function(binned) {
  binned$update_mid <- (binned$bin_start + binned$bin_end) / 2
  ggplot2::ggplot(binned, ggplot2::aes(x=update_mid, y=bin_mean_distance)) +
    ggplot2::geom_line(color="#2c7fb8", linewidth=0.8) +
    ggplot2::geom_point(size=1.6, color="#2c7fb8") +
    ggplot2::labs(x="Training update", y="Mean distance (50-update average)",
      title="PPO training progress on level 1-1",
      subtitle="Mean distance over the last 10 episodes per update, averaged per 50-update window") +
    ggplot2::theme_bw()
}
