# Matched RGB history comparison protocol

## Intervention

Use `MemoryPolicy` in both arms with the same seed-specific initial weights. The four-frame arm starts its GRU from zeros and unrolls only the latest four observations at every scored decision. The continuous arm consumes one observation per decision boundary from spawn, including idle, and carries its hidden state through release and takeover. Both consume only oldest-first uint8 RGB at 64 × 64. Do not feed action history, controller identity, time, pose, collision flags, or geometry into either model. Reset at round boundaries. At takeover, make the first proposal from the observation already consumed; do not feed the takeover frame twice. Freeze epoch 5 as a separate reference, rather than treating it as the matched short-history arm.

## Data and training contract

Before running either arm, freeze disjoint training and development schedules on the pinned benchmark. Balance prefix driver, release index, and idle as in the native deadline benchmark. Use new seed ranges checked against existing schedules; the CPU parity fixtures are debugging inputs only. Preserve the complete RGB prefix from spawn through idle, then store geometry-teacher actions aligned with the pre-action RGB frames. Include all verified legal teacher labels in usable training rounds through pickup or native termination, including teacher branches that fail. Mask prefix and idle observations from the loss, preserve them as context, and report exclusions by stage. Apply the same label mask, action order, supervised targets, sampling, optimizer settings and update count to both arms. Start with two matched training seeds and a fixed final update as the checkpoint rule. Use chronological truncated backpropagation for the continuous arm, carrying detached hidden state across adjacent chunks of the same episode; never carry it across episodes or shuffled clips. Use the same labeled target positions for both arms and report the chosen truncation length and examples per update in the freeze manifest.

Before scaling, verify a real labeled minibatch end to end: assert target alignment, equal unmasked label count, finite gradients in both arms, and reload parity. Measure throughput before estimating cost. Verify the fresh split and freeze the exact data and update budgets before any full run. The current interface checker requires no training:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  python TinyDoom-research/live_handoff/branch_policy/verify_memory_policy.py
```

## Decision rule

Primary endpoint: paired native armor-pickup fraction, continuous minus four-frame, on fresh development handoffs with more than 384 engine tics left at takeover. Use both arms' greedy closed-loop actions. Report paired discordance counts and a 95% descriptive paired bootstrap interval for each seed, resampling handoffs within the prefix-driver strata. Score the first 96 decisions from each native trace, report all scheduled and usable denominators, and show every remaining-time/idle stratum and the frozen epoch-5 reference. Measure CPU proposal latency with one thread, including real frame preprocessing and recurrent state updates. Use a continuous-policy ablation that zeros state immediately before consuming the takeover frame; this isolates the contribution of pre-takeover memory at evaluation while leaving post-takeover recurrence intact.

Only propose a separate confirmation if the primary paired pickup gain is positive at both training seeds and neither loses native pickups to frozen epoch 5 on that population. Treat the interval, latency measurements, and handoff reset ablation as diagnostics for whether the result is worth confirming. Do not reopen the old confirmation, alter the observer-only kiosk, or start training as part of this CPU interface check.
