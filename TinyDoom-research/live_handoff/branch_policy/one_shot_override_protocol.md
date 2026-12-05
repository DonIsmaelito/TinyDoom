# One-shot forward override, synthetic development v1

Freeze this document, the evaluator source, CPU package versions, checkpoint and pinned benchmark/scenario hashes, and exact schedule in `freeze.json` before creating fixtures. Use the e185e43 benchmark revision and ViZDoom 1.3.3. Freeze only the original epoch-5 PixelPolicy and the final step-256 recovery continuation. Do not use previous scores, fixture payloads, training datasets, or holdout/consumed confirmation payloads as inputs. No training or deployment.

Use seeds 78400–78439. Start at 78400 and enumerate the 20 cells in product order, with driver scripted/uniform, release 12/64/160/320/450, idle 0/70; repeat the same 20 cells once with the next 20 seeds. Make one attempt per seed, no replacements. Use the same replay-verified anchor and 96-decision budget for each arm: greedy epoch 5, greedy recovery, and greedy recovery with the following override. At each decision until the first disagreement, obtain both proposals from the same live four RGB frames. At the first disagreement, permanently consume the opportunity; substitute forward only if epoch 5 proposes forward and recovery proposes turn left/right. Otherwise choose recovery's action. After that decision, use only recovery. New callback state per anchor.

Run rule tests before generation. Authenticate the checkpoint seals and benchmark sources. Recorder replays every usable fixture and verifies history bytes and timing; each arm rechecks the anchor. Before accepting scores, verify equality of the epoch-5/recovery shared prefix and history at the first disagreement, exactly one override when required, and exact deterministic trajectory equality to recovery for every no-trigger case (excluding callback timing). Preserve per-decision actions, frames' digests, rewards, and timing, all attempted status reasons, and per-anchor score fields. Halt at first replay or protocol mismatch. The first usable anchor is an end-to-end check and is scored only once for the primary run. CPU wall time limit: 12 minutes for the scoring invocation, with a 15-second margin before new anchors to write and validate artifacts.

Primary estimand: paired pickup fraction, override minus unmodified recovery, across all usable planned handoffs. Secondary comparator: epoch 5. Report raw goals, gains and newly broken pickups, trigger count/fraction, two-sided descriptive paired 95% percentile intervals (10,000 resamples, NumPy default RNG seed 2027, keep the observed usable count fixed in each driver), and median of per-anchor p95 callback decision latency in microseconds. Report results conditioned only on reusable replay status; do not use triggered-only success as the primary denominator. Gate is primary interval lower endpoint strictly positive and positive net pickups against epoch 5. No extra tuning; even a pass does not establish performance on live handoffs.

From the workspace root, run the freeze and evaluation in order. `run-01` must not exist. For a clean reproducibility run use a different output folder and omit `--publish`.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
code=TinyDoom-research/live_handoff/branch_policy
out=TinyDoom-research/results/live-policy-override-dev-v1/run-01
python -u "$code/test_one_shot_override.py" freeze "$out"
python -u "$code/test_one_shot_override.py" run "$out" --publish
```
