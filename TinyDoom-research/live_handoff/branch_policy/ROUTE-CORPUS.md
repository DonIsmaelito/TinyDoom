# TinyDoom route corpus

Use the sealed `ready.json` manifest under `TinyDoom-research/results/live-policy-e185e43-corpus`. A missing ready manifest is a failed or unfinished gate. Paths inside `episodes.train` and `episodes.dev` are relative to the manifest directory. Verify the SHA-256 of the manifest for your run and each referenced NPZ before training. Keep dev episodes separate. The `audited-episodes.json` file also describes every failed or audit-only episode, and `attempts.jsonl` is the append-only first-pass collection log.

## NumPy schema

Each NPZ contains `frames` as uint8 `[T,64,64,3]`, `actions` as uint8 `[T]`, `rewards` as float64 `[T]`, `expert_mask` as bool `[T]`, and scalar `seed`, `success`, and `timeout`. There are no privileged features in these arrays. Use `allow_pickle=False`. The audit metadata records the initial pose for troubleshooting; do not feed it to the model.

Decision `t` uses `frames[t]` as its latest RGB observation. When the transition is nonterminal, `frames[t+1]` is the post-action frame; no post-terminal frame exists. Preserve the terminal decision and raw reward. Form the four-frame context oldest-first by indexing `max(0,t-3)` through `t` with each negative index clamped to zero; do not borrow frames across resets. Train only on decisions in a successful episode with `expert_mask[t] == True`. Frames preceding those decisions may come from intentionally disturbed actions. The deliberately disturbed actions themselves are excluded as targets.

## Collection and replay

The raw engine comes from the immutable benchmark checkout's `collect.py`. The teacher uses a privileged maze extracted from blocking sector lines and the GreenArmor object on a scouting seed before opening either collection split. It follows a shortest-cost grid field rooted at armor, prefers clearance and chooses farther waypoints only when the connecting path is clear. Its action decision uses actual simulator pose to correct direction at every decision. The learner cannot use this information. A fixed seed rule assigns perturbations to one third of resets, with deterministic turn/move disturbances near reset and an opposite turn cluster at decision 24 when the episode is still active. These states provide some recovery contexts, not comprehensive coverage of mid-round handoffs or human trajectories.

Scouting uses seeds 76000–76031. The full corpus uses one attempt per training seed 76032–76191 and per teacher dev seed 77000–77031, with no goal-conditioned retries. A separate scouting seed supplies a forced-turn timeout control that is excluded from both splits. Goals require native non-timeout completion and a reward above 0.5 somewhere in the trace, checked against engine armor. The map can terminate on a decision after the pickup. Every saved route and control is replayed from a fresh raw-engine instance with the recorded actions. Replay checks RGB arrays, exact raw rewards and native terminal metadata. Successful reset episodes and route-label predictions do not estimate student handoff performance.

From the workspace root, run the small end-to-end smoke test first:

```sh
OPENBLAS_NUM_THREADS=1 python -u TinyDoom-research/live_handoff/branch_policy/collect_routes.py --smoke
```

Use `python TinyDoom-research/live_handoff/branch_policy/verify_route_corpus.py path/to/ready.json` for a separate consumer-side check of the hashes, split membership, episode schema, label counts and four-frame alignment.

Full regeneration requires an empty output directory and leaves the existing corpus untouched when supplied a new destination. The full producer writes to the canonical evidence table with fixed split row IDs; do not run it again against that table without coordinating a separate evidence namespace.
