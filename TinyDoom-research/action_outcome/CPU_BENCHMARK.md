# Matched CPU experiments

The Doom action-outcome protocol remains fixed at 1,000 updates per fit, batch 64, AdamW learning rate 0.001, seeds 17 and 29, direct and wall-auxiliary objectives, final checkpoints and the original two validation populations. The CPU run opts into the same pilot entry point with two Torch threads. The preceding two 25-step timing fits are discarded.

From this directory, follow README.md through input download and prepare. Then run:

~~~sh
python pilot.py timing --device cpu --inputs "$R/inputs" --out "$R/timing"
python pilot.py train --device cpu --steps 1000 --inputs "$R/inputs" --out "$R/models"
python pilot.py score --inputs "$R/inputs" --models "$R/models" --baseline "$R/baseline/baseline.npy" --out "$R/score"
~~~

The controller panel uses the archived research code and original model weights from bundle revision ada799a96aff23bab386398cdab2d7989081ac47. Provide an external checkout of that revision at HANDOFF_ROOT with its checked-in research files (including both paired checkpoint directories), and a detached checkout of e185e43f3efd74424f5ba88aeb75225b09b16d67 at $HANDOFF_ROOT/TinyDoom-live-benchmark. Pin Python 3.12, CPU PyTorch, ViZDoom 1.3.3, Pillow, tqdm and NumPy. Use the native CPU benchmark's standalone import adapter. Keep output outside Git.

~~~sh
export PYTHONPATH="$HANDOFF_ROOT/TinyDoom-research/live_handoff/branch_policy:$HANDOFF_ROOT/TinyDoom-research/standalone"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ALSOFT_DRIVERS=null
python controller_panel.py --workers 2 --out "$R/policy-panel"
~~~

Panel seeds 412000 through 412099 cycle the original 20-cell driver, release and idle schedule. Score all surviving starts to the round's own deadline. Also score the first 96 decisions of those exact traces. Compare scripted exploration, map-aware teacher, greedy epoch 5, four-frame vs continuous-history GRU, and training on route vs learner-visited states (both initializations of each learned variant). Repeat the full RGB prefix for continuous memory and consume the handoff observation exactly once. Physically replay the prefix for every controller and verify native time, pose-related state and four RGB frames. Report both gains and losses and a paired 95% interval stratified by prefix driver. This is an additional development schedule. The PPO policies used a separate fresh-reset task in the original study.

If an ensemble earns the original offline pickup gate, run its decision prospectively on 300 fresh simulator starts (410000 through 410299). Make the choice from the four RGB frames before evaluating any candidate and share the original limits across the three replayed futures. Compare to continuing and an equal random left/right turn. The command enforces the saved gate.

~~~sh
python replay_selector.py --models "$R/models" --metrics "$R/score/metrics.json" --out "$R/selector-confirmation"
~~~

To load the archived policy panel from the supplied research bundle, these commands create two detached worktrees. Run them from a clone that contains the base handoff. Keep both paths external.

~~~sh
BUNDLE="$(python3 "$(git rev-parse --show-toplevel)/research-archive/restore.py")"
git fetch origin live-doom-handoff
git bundle verify "$BUNDLE"
git fetch "$BUNDLE" refs/heads/qualia/research-handoff-2026-12
git worktree add --detach "$HANDOFF_ROOT" ada799a96aff23bab386398cdab2d7989081ac47
git worktree add --detach "$HANDOFF_ROOT/TinyDoom-live-benchmark" e185e43f3efd74424f5ba88aeb75225b09b16d67
~~~

The optional visual readouts use the same training-only labels and validation seeds. The companion forecast PR supplies the independent Doom shift calibration in its aggregate Doom summary or via doom_forecasts.py. EPOCH17 is the weights-only file under TinyDoom-research/results/training/cnn-k4-30ep-seed0-cont-v1 in the research handoff. Its SHA-256 is a96175ac59240792d9bd5e2e1769c486fca4cdc185d433fd5a3ceb75de0fcd22. SELECTOR_CONTROLS.md specifies the features, settings, controls and pairing.

~~~sh
python selector_controls.py --inputs "$R/inputs" --scores "$R/score/predictions.csv" --metrics "$R/score/metrics.json" --out "$R/selector-controls.json"
python pretrained_probe.py --inputs "$R/inputs" --checkpoint "$EPOCH17" --out "$R/encoder-probe.json"
python imagined_pickups.py --inputs "$R/inputs" --checkpoint "$EPOCH17" --calibration "$DOOM_CALIBRATION_JSON" --out "$R/imagined-pickups.json"
~~~

For a positive and a negative example from each saved block, replay the first changed success and first changed failure in seed order. This audit regenerates all four starting frames, makes the model's decision before playing the continuations, checks all twelve button traces through pickup or timeout, and compares the outcomes with the archived labels.

~~~sh
python verify_saved_choices.py --inputs "$R/inputs" --controls "$R/selector-controls.json" --models "$R/models" --out "$R/saved-replay.json"
~~~

To describe which starts different players solved, run panel_overlap.py on the completed panel. It reports the union of the nine learned players' successes, overlap with the map teacher, and extra pickups after decision 96. The union uses hindsight over entire runs and is an exploratory count.

~~~sh
python panel_overlap.py --rows "$R/policy-panel/rows.jsonl" --out "$R/policy-panel/overlap.json"
~~~

The follow-up policy voting test uses the same archived research checkout and environment as the panel. POLICY_VOTE.md freezes the schedule, references and thresholds. Each member of the vote sees exactly its own normal rolling four-frame window.

~~~sh
python policy_vote.py --workers 4 --out "$R/policy-vote"
~~~
