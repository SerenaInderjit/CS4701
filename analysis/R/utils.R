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

# Proportion CI using base R (Wilson score interval; no continuity correction).
proportion_ci <- function(successes, n, conf = 0.95) {
  successes <- as.numeric(successes)
  n <- as.numeric(n)
  if (length(successes) != 1 || length(n) != 1 || anyNA(successes) || anyNA(n) ||
      any(n <= 0) || any(successes < 0) || any(successes > n)) {
    return(data.frame(ci_low = NA_real_, ci_high = NA_real_))
  }
  ci <- suppressWarnings(stats::prop.test(successes, n, conf.level = conf, correct = FALSE)$conf.int)
  data.frame(ci_low = max(0, as.numeric(ci[1])), ci_high = min(1, as.numeric(ci[2])))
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
