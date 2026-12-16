# Input loading, validation, and provenance.

load_inputs <- function(project_root = NULL, analysis_dir = "analysis") {
  root <- get_project_root(project_root)
  adir <- file.path(root, analysis_dir)
  paths <- list(
    root=root,
    analysis_dir=adir,
    episodes=file.path(adir,'data','episodes.json'),
    summary=file.path(adir,'data','summary.json'),
    training=file.path(adir,'data','training.json'),
    results_dir=file.path(adir,'results'),
    tables_dir=file.path(adir,'results','tables'),
    plots_dir=file.path(adir,'plots')
  )
  for (nm in c('episodes','summary','training')) assert_true(file.exists(paths[[nm]]), paste('Missing input:', paths[[nm]]))
  episodes <- jsonlite::fromJSON(paths$episodes, simplifyDataFrame=TRUE)
  summary <- jsonlite::fromJSON(paths$summary, simplifyDataFrame=TRUE)
  training <- jsonlite::fromJSON(paths$training, simplifyDataFrame=TRUE)
  assert_true(is.data.frame(episodes) && nrow(episodes)>0, 'episodes.json must be a non-empty array')
  for (col in c('policy','level','completion','distance')) assert_true(col %in% names(episodes), paste('episodes.json missing column:', col))
  # completion must be logical or 0/1
  comp <- episodes$completion
  assert_true(is.logical(comp) || all(comp %in% c(0,1,TRUE,FALSE,NA)), 'completion must be logical or 0/1')
  episodes$completion <- as.logical(episodes$completion)
  # no duplicate (policy, level, episode)
  if (all(c('episode') %in% names(episodes))) {
    dups <- duplicated(episodes[, c('policy','level','episode')])
    assert_true(!any(dups), paste('Duplicate (policy,level,episode) rows:', sum(dups)))
  }
  assert_true(is.data.frame(training), 'training.json must be an array')
  if (nrow(training) > 0) assert_true('update' %in% names(training) || 'step' %in% names(training), 'training rows must have update/step')
  if (!'deterministic' %in% names(episodes)) episodes$deterministic <- NA
  episodes$stochastic <- is_stochastic(episodes$policy, episodes$deterministic)
  dir.create(paths$results_dir, recursive=TRUE, showWarnings=FALSE)
  dir.create(paths$tables_dir, recursive=TRUE, showWarnings=FALSE)
  dir.create(paths$plots_dir, recursive=TRUE, showWarnings=FALSE)
  list(paths=paths, episodes=episodes, summary=summary, training=training)
}

build_provenance <- function(paths) {
  pkgs <- c('jsonlite','ggplot2','dplyr','broom','sandwich','lmtest')
  versions <- setNames(lapply(pkgs, function(p) as.character(utils::packageVersion(p))), pkgs)
  list(
    timestamp_utc=format(Sys.time(), '%Y-%m-%dT%H:%M:%SZ', tz='UTC'),
    r_version=R.version.string,
    packages=versions,
    inputs=list(
      episodes_md5=unname(tools::md5sum(paths$episodes)),
      summary_md5=unname(tools::md5sum(paths$summary)),
      training_md5=unname(tools::md5sum(paths$training))
    )
  )
}
