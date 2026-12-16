# Model/contrast helpers.
completion_rates_table <- function(dat) {
  combos <- unique(data.frame(
    policy = as.character(dat$policy),
    level = as.character(dat$level),
    stringsAsFactors = FALSE
  ))
  policy_rank <- match(combos$policy, preferred_policy_order(combos$policy))
  combos <- combos[order(combos$level, policy_rank, combos$policy), , drop = FALSE]

  rows <- vector("list", nrow(combos))
  for (i in seq_len(nrow(combos))) {
    sub <- dat[as.character(dat$policy) == combos$policy[i] &
                 as.character(dat$level) == combos$level[i], , drop = FALSE]
    n <- nrow(sub)
    successes <- sum(sub$completion == TRUE, na.rm = TRUE)
    ci <- proportion_ci(successes, n)
    distance <- sub$distance
    rows[[i]] <- data.frame(
      policy = combos$policy[i],
      level = combos$level[i],
      n = n,
      successes = successes,
      failures = n - successes,
      completion_rate = successes / n,
      ci_low = ci$ci_low[1],
      ci_high = ci$ci_high[1],
      ci_method = "Wilson score (prop.test)",
      mean_distance = if (all(is.na(distance))) NA_real_ else mean(distance, na.rm = TRUE),
      sd_distance = if (sum(!is.na(distance)) < 2) NA_real_ else stats::sd(distance, na.rm = TRUE),
      median_distance = if (all(is.na(distance))) NA_real_ else stats::median(distance, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  }
  do.call(rbind, rows)
}

fit_logistic <- function(dat) {
  model <- suppressWarnings(stats::glm(
    completion ~ policy, data = dat, family = stats::binomial()
  ))
  tidy_df <- suppressWarnings(suppressMessages(
    as.data.frame(broom::tidy(model, conf.int = TRUE))
  ))
  list(model = model, tidy = tidy_df)
}

fit_distance_robust <- function(dat) {
  model <- stats::lm(distance ~ policy, data = dat)
  vcov_hc1 <- sandwich::vcovHC(model, type = "HC1")
  ct <- lmtest::coeftest(model, vcov_hc1)
  critical <- stats::qt(0.975, df = stats::df.residual(model))
  tidy_df <- data.frame(
    term = rownames(ct),
    estimate = ct[, "Estimate"],
    std_error = ct[, "Std. Error"],
    statistic = ct[, "t value"],
    p_value = ct[, "Pr(>|t|)"],
    conf_low = ct[, "Estimate"] - critical * ct[, "Std. Error"],
    conf_high = ct[, "Estimate"] + critical * ct[, "Std. Error"],
    row.names = NULL,
    stringsAsFactors = FALSE
  )
  list(model = model, tidy = tidy_df, vcov = vcov_hc1)
}

# Linear contrast (group_a - group_b) from a fitted model with a `policy`
# factor whose reference level is the first level.
model_contrast <- function(model, vcov_mat, group_a, group_b, reference, dist = c("normal", "t")) {
  dist <- match.arg(dist)
  coefs <- stats::coef(model)
  weights <- rep(0, length(coefs))
  names(weights) <- names(coefs)
  term_for <- function(group) {
    if (group == reference) NA_character_ else paste0("policy", group)
  }
  term_a <- term_for(group_a)
  term_b <- term_for(group_b)
  if (!is.na(term_a)) {
    if (!term_a %in% names(coefs)) stop("Coefficient not found: ", term_a, call. = FALSE)
    weights[[term_a]] <- weights[[term_a]] + 1
  }
  if (!is.na(term_b)) {
    if (!term_b %in% names(coefs)) stop("Coefficient not found: ", term_b, call. = FALSE)
    weights[[term_b]] <- weights[[term_b]] - 1
  }
  estimate <- sum(weights * coefs)
  variance <- as.numeric(t(weights) %*% vcov_mat %*% weights)
  std_error <- if (is.finite(variance) && variance > 0) sqrt(variance) else NA_real_
  if (is.na(std_error) || std_error == 0) {
    return(list(estimate = estimate, std_error = std_error, statistic = NA_real_,
                p_value = NA_real_, conf_low = NA_real_, conf_high = NA_real_))
  }
  statistic <- estimate / std_error
  if (dist == "normal") {
    p_value <- 2 * stats::pnorm(-abs(statistic))
    critical <- stats::qnorm(0.975)
  } else {
    df <- stats::df.residual(model)
    p_value <- 2 * stats::pt(-abs(statistic), df = df)
    critical <- stats::qt(0.975, df = df)
  }
  list(
    estimate = estimate,
    std_error = std_error,
    statistic = statistic,
    p_value = p_value,
    conf_low = estimate - critical * std_error,
    conf_high = estimate + critical * std_error
  )
}

risk_difference_contrast <- function(dat, group_a, group_b) {
  stats_for <- function(group) {
    sub <- dat[as.character(dat$policy) == group, , drop = FALSE]
    c(n = nrow(sub), successes = sum(sub$completion == TRUE, na.rm = TRUE))
  }
  a <- stats_for(group_a)
  b <- stats_for(group_b)
  p_a <- a[["successes"]] / a[["n"]]
  p_b <- b[["successes"]] / b[["n"]]
  estimate <- p_a - p_b
  std_error <- sqrt(p_a * (1 - p_a) / a[["n"]] + p_b * (1 - p_b) / b[["n"]])
  if (!is.finite(std_error) || std_error == 0) {
    p_value <- if (estimate == 0) 1 else NA_real_
    return(list(estimate = estimate, std_error = std_error, statistic = NA_real_,
                p_value = p_value, conf_low = estimate, conf_high = estimate))
  }
  statistic <- estimate / std_error
  list(
    estimate = estimate,
    std_error = std_error,
    statistic = statistic,
    p_value = 2 * stats::pnorm(-abs(statistic)),
    conf_low = max(-1, estimate - 1.96 * std_error),
    conf_high = min(1, estimate + 1.96 * std_error)
  )
}

choose_dqn_eps_policy <- function(policies) {
  policies <- as.character(policies)
  if ("dqn_eps005" %in% policies) return("dqn_eps005")
  candidates <- sort(grep("^dqn_eps", policies, value = TRUE))
  if (length(candidates) > 0) candidates[1] else NULL
}

# Planned contrasts: every non-reference policy vs the reference (random),
# plus ppo_sampled vs dqn_eps005 when both are present. One row per pair per
# model/scale (logistic log-odds, completion risk difference, HC1 distance).
# The log-odds rows are the raw glm contrasts; see the separation caveat in
# run_all() (a 0/100 reference group makes Wald log-odds intervals unstable,
# which is why the risk-difference rows are reported alongside).
build_planned_contrasts <- function(logistic_fit, distance_fit, dat, reference) {
  policies <- levels(dat$policy)
  dqn_policy <- choose_dqn_eps_policy(policies)
  pairs <- list()
  for (policy in setdiff(policies, reference)) {
    pairs[[length(pairs) + 1]] <- list(group_a = policy, group_b = reference,
                                       contrast = paste0(policy, "_vs_", reference))
  }
  if (!is.null(dqn_policy) && "ppo_sampled" %in% policies && dqn_policy != "ppo_sampled") {
    pairs[[length(pairs) + 1]] <- list(
      group_a = "ppo_sampled", group_b = dqn_policy,
      contrast = paste0("ppo_sampled_vs_", dqn_policy)
    )
  }

  rows <- list()
  add_row <- function(pair, model_name, outcome, scale, result) {
    rows[[length(rows) + 1]] <<- data.frame(
      contrast = pair$contrast,
      group_a = pair$group_a,
      group_b = pair$group_b,
      model = model_name,
      outcome = outcome,
      scale = scale,
      estimate = result$estimate,
      std_error = result$std_error,
      statistic = result$statistic,
      p_value = result$p_value,
      conf_low = result$conf_low,
      conf_high = result$conf_high,
      stringsAsFactors = FALSE
    )
  }

  for (pair in pairs) {
    add_row(pair, "completion_logistic", "completion", "log_odds",
            model_contrast(logistic_fit$model, stats::vcov(logistic_fit$model),
                           pair$group_a, pair$group_b, reference, dist = "normal"))
    add_row(pair, "completion_risk_diff", "completion", "risk_difference",
            risk_difference_contrast(dat, pair$group_a, pair$group_b))
    add_row(pair, "distance_ols_hc1", "distance", "distance",
            model_contrast(distance_fit$model, distance_fit$vcov,
                           pair$group_a, pair$group_b, reference, dist = "t"))
  }

  contrasts <- do.call(rbind, rows)
  # Holm adjustment across the planned contrast family (all rows above).
  contrasts$p_adj_holm <- stats::p.adjust(contrasts$p_value, method = "holm")
  contrasts
}
