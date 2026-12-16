# Canonical analysis entrypoint.
# Run from repo root: Rscript analysis/regression.R
# For a separate analysis set: Rscript analysis/regression.R --analysis-dir analysis_crosslevel
#
# Sources modular analysis pieces (each <200 lines) and runs the full analysis.
# Sourcing this file does NOT auto-run (guard at bottom); call run_all().

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(sub("^--file=", "", file_arg[1])) else file.path(getwd(), "analysis")

trailing <- commandArgs(trailingOnly = TRUE)
analysis_dir <- "analysis"
if (length(trailing) >= 2) {
  for (i in seq_len(length(trailing) - 1)) {
    if (trailing[i] == "--analysis-dir") analysis_dir <- trailing[i + 1]
  }
}

for (f in c("R/utils.R","R/models.R","R/plots_tables.R","R/io.R","R/baseline_policy_comparison.R","R/greedy_vs_sampled.R","R/ppo_vs_dqn.R","R/training_trend.R","R/reward_loss_relationships.R","R/run_all.R")) {
  source(file.path(script_dir, f), local = FALSE)
}

if (sys.nframe() == 0L) {
  run_all(analysis_dir = analysis_dir)
}
