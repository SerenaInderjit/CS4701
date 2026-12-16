# Simple relationship models (summary(lm) outputs).

run_reward_distance_relationships <- function(episodes) {
  rows <- list(); fits <- list()
  for (lv in sort(unique(as.character(episodes$level)))) {
    dat <- episodes %>% filter(level == lv)
    dat$policy_base <- base_policy(dat$policy)
    dat <- dat %>% filter(is_stochastic(policy, deterministic))
    if (nrow(dat) == 0) next
    means <- aggregate(distance ~ policy + policy_base, data=dat, FUN=mean, na.rm=TRUE)
    means$family <- ifelse(means$policy_base == 'random', 'random',
                    ifelse(grepl('^ppo', means$policy_base), 'ppo', 'dqn'))
    keep <- c()
    for (fam in c('ppo','dqn')) {
      m <- means[means$family == fam, , drop=FALSE]
      if (nrow(m) > 0) keep <- c(keep, m$policy[which.max(m$distance)])
    }
    for (pol in keep) {
      d <- dat[dat$policy == pol, , drop=FALSE]
      if (nrow(d) < 5 || sd(d$reward, na.rm=TRUE) == 0) next
      fit <- stats::lm(distance ~ reward, data=d)
      s <- summary(fit)
      co <- as.data.frame(s$coefficients)
      co$term <- rownames(co); rownames(co) <- NULL
      co$level <- lv; co$policy <- pol
      rows[[length(rows)+1]] <- co
      fits[[paste(lv, pol, sep='__')]] <- list(level=lv, policy=pol, fit=fit)
    }
  }
  list(table = if (length(rows)>0) do.call(rbind, rows) else data.frame(), fits=fits)
}

run_loss_distance_relationships <- function(training) {
  rows <- list(); fits <- list()
  for (rid in sort(unique(as.character(training$run_id)))) {
    d <- training[training$run_id == rid, , drop=FALSE]
    alg <- as.character(d$algorithm[1])
    if (alg == 'ppo') {
      predictors <- c('policy_loss','value_loss')
    } else if (alg == 'dqn') {
      predictors <- c('loss')
    } else next
    for (xcol in predictors) {
      ycol <- 'mean_distance'
      if (!(xcol %in% names(d)) || !(ycol %in% names(d))) next
      dd <- d[is.finite(d[[xcol]]) & is.finite(d[[ycol]]), , drop=FALSE]
      if (nrow(dd) < 10 || sd(dd[[xcol]], na.rm=TRUE) == 0) next
      f <- stats::as.formula(paste(ycol, '~', xcol))
      fit <- stats::lm(f, data=dd)
      s <- summary(fit)
      co <- as.data.frame(s$coefficients)
      co$term <- rownames(co); rownames(co) <- NULL
      co$run_id <- rid; co$algorithm <- alg; co$predictor <- xcol
      rows[[length(rows)+1]] <- co
      fits[[paste(rid, xcol, sep='__')]] <- list(run_id=rid, algorithm=alg, predictor=xcol, fit=fit)
    }
  }
  list(table = if (length(rows)>0) do.call(rbind, rows) else data.frame(), fits=fits)
}
