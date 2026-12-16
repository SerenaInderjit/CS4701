# PPO learning trend over training (binned OLS).
run_training_trend <- function(training) {
  ppo <- training %>% filter(algorithm=='ppo')
  assert_true(nrow(ppo) > 0, 'Training trend requires PPO rows in training.json')
  assert_true('update' %in% names(ppo), 'Training trend requires update column')
  ppo <- ppo %>% arrange(update) %>% group_by(update) %>% slice_tail(n=1) %>% ungroup() # dedupe resumed runs
  max_update <- max(ppo$update, na.rm=TRUE)
  coverage <- nrow(ppo) / max_update
  if (coverage < 0.95) warning(sprintf('Training trend: PPO update coverage is %.1f%% (<95%%)', 100*coverage), call.=FALSE)
  ppo$bin <- floor((ppo$update - 1) / 50)
  binned <- ppo %>% group_by(bin) %>% summarise(bin_start=min(update), bin_end=max(update), n_updates=n(),
    bin_mean_distance=mean(mean_distance, na.rm=TRUE), bin_mean_reward=mean(mean_reward, na.rm=TRUE),
    bin_mean_entropy=mean(entropy, na.rm=TRUE), bin_mean_policy_loss=mean(policy_loss, na.rm=TRUE),
    bin_mean_value_loss=mean(value_loss, na.rm=TRUE), bin_mean_explained_variance=mean(explained_variance, na.rm=TRUE), .groups='drop')
  dist_fit <- stats::lm(bin_mean_distance ~ bin, data=binned)
  ent_fit <- stats::lm(bin_mean_entropy ~ bin, data=binned)
  dist_tidy <- as.data.frame(broom::tidy(dist_fit, conf.int=TRUE))
  ent_tidy <- as.data.frame(broom::tidy(ent_fit, conf.int=TRUE))
  dist_glance <- as.data.frame(broom::glance(dist_fit))
  ent_glance <- as.data.frame(broom::glance(ent_fit))
  dist_slope <- slope_summary(dist_tidy, dist_glance, per_1000_multiplier=20)
  ent_slope <- slope_summary(ent_tidy, ent_glance, per_1000_multiplier=20)
  # Loss summary (descriptive): first/last/mean for available loss metrics
  loss_rows <- list()
  add_loss <- function(df, label, xcol, ycol) {
    v <- df[[ycol]]; x <- df[[xcol]]
    ok <- is.finite(v) & is.finite(x)
    if (sum(ok) < 2) return(NULL)
    v <- v[ok]; x <- x[ok]
    ord <- order(x); v <- v[ord]; x <- x[ord]
    n <- length(v)
    tail_n <- max(1, floor(n * 0.1))
    data.frame(series=label, metric=ycol, n=n, x_start=min(x), x_end=max(x),
      first=mean(head(v, tail_n)), last=mean(tail(v, tail_n)), mean=mean(v), min=min(v), max=max(v),
      stringsAsFactors=FALSE)
  }
  for (rid in unique(as.character(training$run_id))) {
    d <- training[as.character(training$run_id)==rid, , drop=FALSE]
    alg <- as.character(d$algorithm[1])
    if (alg == 'ppo') {
      for (m in c('policy_loss','value_loss','entropy')) if (m %in% names(d)) loss_rows[[length(loss_rows)+1]] <- add_loss(d, rid, 'update', m)
    } else if (alg == 'dqn') {
      for (m in c('loss')) if (m %in% names(d)) loss_rows[[length(loss_rows)+1]] <- add_loss(d, rid, 'step', m)
    }
  }
  loss_summary <- if (length(loss_rows)>0) do.call(rbind, loss_rows[!sapply(loss_rows, is.null)]) else data.frame()

  list(status='ok', n_rows_raw=nrow(training %>% filter(algorithm=='ppo')), n_rows_deduped=nrow(ppo),
       coverage=coverage, n_bins=nrow(binned), binned=binned,
       distance_model=list(tidy=dist_tidy, glance=dist_glance, slope=dist_slope, fit=dist_fit),
       entropy_model=list(tidy=ent_tidy, glance=ent_glance, slope=ent_slope, fit=ent_fit),
       loss_summary=loss_summary,
       caveat='Training updates are autocorrelated; binned OLS is a descriptive trend summary, not independent-sample inference.')
}
