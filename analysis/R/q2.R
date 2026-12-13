# Q2: sampled vs greedy PPO (descriptive; greedy is deterministic).
run_q2 <- function(episodes) {
  q1_data <- episodes %>% filter(level=='1-1') %>% mutate(completion=as.logical(completion))
  ppo_sampled <- q1_data %>% filter(policy=='ppo_sampled')
  ppo_greedy <- q1_data %>% filter(policy=='ppo_greedy')
  assert_true(nrow(ppo_sampled)>0,'Q2 requires ppo_sampled rows')
  assert_true(nrow(ppo_greedy)>0,'Q2 requires ppo_greedy rows')
  sampled_rate <- mean(ppo_sampled$completion); greedy_rate <- mean(ppo_greedy$completion)
  sampled_ci <- wilson_ci(sum(ppo_sampled$completion), nrow(ppo_sampled))
  greedy_ci <- wilson_ci(sum(ppo_greedy$completion), nrow(ppo_greedy))
  failures <- ppo_sampled %>% filter(!completion); failure_summary <- summarise_failures(failures)
  list(status='ok', level='1-1',
       warning='Greedy episodes are identical deterministic trajectories, not independent draws. Treat greedy CIs and sampled-vs-greedy as descriptive, not inferential.',
       sampled=list(policy='ppo_sampled', n=nrow(ppo_sampled), successes=sum(ppo_sampled$completion), completion_rate=sampled_rate, ci_low=sampled_ci$ci_low[1], ci_high=sampled_ci$ci_high[1], mean_distance=mean(ppo_sampled$distance), sd_distance=stats::sd(ppo_sampled$distance)),
       greedy=list(policy='ppo_greedy', n=nrow(ppo_greedy), successes=sum(ppo_greedy$completion), completion_rate=greedy_rate, ci_low=greedy_ci$ci_low[1], ci_high=greedy_ci$ci_high[1], ci_label='descriptive_only (deterministic)', mean_distance=mean(ppo_greedy$distance), sd_distance=if(nrow(ppo_greedy)<2) NA_real_ else stats::sd(ppo_greedy$distance)),
       difference=list(completion_rate=sampled_rate-greedy_rate, mean_distance=mean(ppo_sampled$distance)-mean(ppo_greedy$distance)),
       sampled_failures=failure_summary, sampled_failure_rows=failures %>% select(policy, level, episode, distance, length, reward))
}
