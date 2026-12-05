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
