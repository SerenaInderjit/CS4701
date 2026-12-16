# Greedy vs sampled PPO (descriptive; greedy is deterministic).
run_greedy_vs_sampled <- function(episodes) {
  level_data <- episodes %>% filter(level=='1-1') %>% mutate(completion=as.logical(completion))
  ppo_sampled <- level_data %>% filter(policy=='ppo_sampled')
  ppo_greedy <- level_data %>% filter(policy=='ppo_greedy')
  assert_true(nrow(ppo_sampled)>0,'Greedy-vs-sampled comparison requires ppo_sampled rows')
  assert_true(nrow(ppo_greedy)>0,'Greedy-vs-sampled comparison requires ppo_greedy rows')
  samp_rate <- completion_rates_table(ppo_sampled)
  greedy_rate <- completion_rates_table(ppo_greedy)
  list(
    sampled=as.list(samp_rate[1,]),
    greedy=as.list(greedy_rate[1,]),
    sampled_failures=summarise_failures(ppo_sampled %>% filter(!completion)),
    warning='PPO greedy is deterministic (argmax). Reported as descriptive; no hypothesis test against stochastic sampled episodes.'
  )
}
