# Shared utilities for regression analysis.
suppressPackageStartupMessages({
  library(jsonlite)
  library(dplyr)
  library(ggplot2)
  library(broom)
  library(sandwich)
  library(lmtest)
})

assert_true <- function(condition, message) {
  if (!isTRUE(condition)) {
    stop(message, call. = FALSE)
  }
  invisible(TRUE)
}

get_project_root <- function(project_root = NULL) {
  if (!is.null(project_root)) {
    return(project_root)
  }
  # When run as `Rscript analysis/regression.R`, --file= gives the script path.
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    script_path <- sub("^--file=", "", file_arg[1])
    script_dir <- dirname(script_path)
    if (basename(script_dir) == "analysis" &&
        file.exists(file.path(script_dir, "..", "analysis", "data", "episodes.json"))) {
      return(normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = FALSE))
    }
    if (file.exists(file.path(script_dir, "data", "episodes.json"))) {
      # script_dir is analysis/ itself under some invocations
      return(normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = FALSE))
    }
  }
  if (file.exists(file.path("analysis", "data", "episodes.json"))) {
    return(".")
  }
  if (file.exists(file.path("data", "episodes.json")) &&
      basename(getwd()) == "analysis") {
    return("..")
  }
  "."
}

# Wilson score interval for a binomial proportion, written out manually.
# Returns a one-row data.frame (per successes/n pair) with ci_low/ci_high.
wilson_ci <- function(successes, n, z = 1.96) {
  successes <- as.numeric(successes)
  n <- as.numeric(n)
  if (anyNA(successes) || anyNA(n) || any(n <= 0) ||
      any(successes < 0) || any(successes > n)) {
    stop("wilson_ci(): successes must be in [0, n] and n must be > 0", call. = FALSE)
  }
  p_hat <- successes / n
  denominator <- 1 + z^2 / n
  centre <- (p_hat + z^2 / (2 * n)) / denominator
  half_width <- z * sqrt(p_hat * (1 - p_hat) / n + z^2 / (4 * n^2)) / denominator
  data.frame(
    ci_low = pmax(0, centre - half_width),
    ci_high = pmin(1, centre + half_width)
  )
}

validate_wilson_ci <- function() {
  ci_82 <- wilson_ci(82, 100)
  ci_0 <- wilson_ci(0, 100)
  stopifnot(
    "wilson_ci(82, 100) lower should be approx 0.732 (tol 0.002)" =
      abs(ci_82$ci_low - 0.732) <= 0.002,
    "wilson_ci(82, 100) upper should be approx 0.883 (tol 0.002)" =
      abs(ci_82$ci_high - 0.883) <= 0.002,
    "wilson_ci(0, 100) upper should be approx 0.036 (tol 0.002)" =
      abs(ci_0$ci_high - 0.036) <= 0.002,
    "wilson_ci(0, 100) lower should be 0" =
      abs(ci_0$ci_low - 0) <= 0.002
  )
  invisible(TRUE)
}

# Stochastic policies: deterministic == FALSE. Labels with a missing
# deterministic flag fall back to the naming convention documented in
# analysis/README.md (random / *_sampled / dqn_eps* are stochastic).
is_stochastic <- function(policy, deterministic) {
  policy <- as.character(policy)
  known <- !is.na(deterministic)
  stochastic <- rep(FALSE, length(policy))
  stochastic[known] <- deterministic[known] == FALSE
  if (any(!known)) {
    fallback <- policy %in% c("random", "ppo_sampled") |
      grepl("_sampled$", policy) |
      grepl("^dqn_eps", policy)
    stochastic[!known] <- fallback[!known]
  }
  stochastic
}

preferred_policy_order <- function(policies) {
  policies <- unique(as.character(policies))
  preferred <- c("random", "ppo_sampled", "dqn_eps005")
  ordered <- intersect(preferred, policies)
  dqn_eps <- sort(grep("^dqn_eps", policies, value = TRUE))
  ordered <- c(ordered, setdiff(dqn_eps, ordered))
  c(ordered, sort(setdiff(policies, ordered)))
}

ordered_policy_factor <- function(policy, reference = "random") {
  levels <- preferred_policy_order(unique(as.character(policy)))
  if (!reference %in% levels) {
    reference <- levels[1]
    warning("Reference policy '", "random", "' not present; using '",
            reference, "' as reference", call. = FALSE)
  }
  factor(as.character(policy), levels = c(reference, setdiff(levels, reference)))
}
