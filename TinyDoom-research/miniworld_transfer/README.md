# Does TinyDoom know which way the camera turned in a second game?

For the frozen CNN and ConvGRU comparison in both games, see [the matched results](MATCHED_RESULTS.md), [the protocol](HISTORY.md) and [the aggregate scores](matched-results).

Run the frozen replication first. The question is whether the Doom epoch-17 world model can associate a button sequence with the right visual future in a game it has never seen. A second question is whether training on Doom helps the model adapt to the new game. Keep these results separate. This study measures image prediction. The live kiosk and the separate Doom pickup pilot have their own protocols.

## Why MiniWorld Maze

MiniWorld draws a first-person RGB view and generates a room layout by randomized recursive backtracking. The maze exposes exactly forward, turn left, and turn right. The player can reach a red box; the short prediction test can run without learning that goal. Use the standard Maze environment with five rows and five columns, native movement steps, and domain randomization off. Different engines still have different rotation increments, fields of view, collision rules, textures, and lighting. Matching the button names does not match the camera trajectory. Record yaw and displacement alongside forecasts as diagnostics. [Farama maze implementation](https://github.com/Farama-Foundation/Miniworld/blob/master/miniworld/envs/maze.py) · [Engine](https://github.com/Farama-Foundation/Miniworld/blob/master/miniworld/miniworld.py) · [Pinned package](https://pypi.org/project/miniworld/2.1.0/)

Pong and Breakout already tested adaptation to a new visual domain. Across two seeds, Doom initialization helped ten-step MAE versus scratch, but whole-screen persistence won in both games. A second Doom map would isolate layout changes while retaining the renderer. DeepMind Lab is a good subsequent first-person test with rich environments, a separate build, and a configurable action interface. MiniWorld is the narrower first test of camera motion across renderers. The Atari runs are in the research bundle below, in atari/atari-transfer-results.md. [DeepMind Lab](https://github.com/google-deepmind/lab) · [Action-conditional video prediction](https://arxiv.org/abs/1507.08750)

## Reproduce the engineering check on CPU

From this PR's repository root, on Ubuntu 22.04 with Python 3.11 and Mesa:

~~~sh
python3.11 -m venv /tmp/mw-env
. /tmp/mw-env/bin/activate
B=TinyDoom-research/miniworld_transfer
python -m pip install -r "$B/requirements.txt"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
sudo apt-get install xvfb xauth libglu1-mesa libgl1-mesa-dri
export LIBGL_ALWAYS_SOFTWARE=1
R=$(mktemp -d)
export R
xvfb-run -a python "$B/collect_forks.py" --first-seed 9000 --count 8 --verify-replay --out "$R/smoke"
~~~

Provide the weights-only archive from the research handoff (the checkpoint for painting pictures). The following extracts it from the existing bundle without switching branches. Set BUNDLE to its absolute path. The action-outcome pilot release has different weights.

~~~sh
: "${BUNDLE:?Set the path to tinydoom-research-handoff.bundle}"
git fetch "$BUNDLE" refs/heads/qualia/research-handoff-2026-12
git show ada799a96aff23bab386398cdab2d7989081ac47:TinyDoom-research/results/training/cnn-k4-30ep-seed0-cont-v1/weights-only.pt > "$R/epoch17.pt"
echo "a96175ac59240792d9bd5e2e1769c486fca4cdc185d433fd5a3ceb75de0fcd22  $R/epoch17.pt" | sha256sum -c -
python "$B/score_frozen.py" --forks "$R/smoke" --checkpoint "$R/epoch17.pt" --out "$R/smoke.csv"
python "$B/summarize.py" --forks "$R/smoke" --scores "$R/smoke.csv" --out "$R/smoke.json"
~~~

An engine reset replays the same 12-button prefix for each of three futures. All three must share the original RGB prefix hash, layout hash, clock, pose, and heading. Action numbers are translated by name: Doom forward/left/right are 0/1/2 and MiniWorld forward/left/right are 2/0/1. Each action lasts one MiniWorld step. The three sequences are ten forward, two left then eight forward, and two right then eight forward. Frames are resized with the Doom collector's BOX filter. Native completion and truncation stop each branch. The masks exclude missing future frames. The one-frame CNN sees one RGB anchor and the prescribed buttons. Pose, goals, masks, layout IDs, and displacement stay out of the model. The included workflow replays each smoke start twice, checks all arrays byte-for-byte and verifies opposite yaw directions.

## Completed CPU development result

On 128 scheduled seeds, 127 reached the branch point and all 127 had complete five-decision comparisons (125 distinct layouts). The frozen model had a **+0.01231** swap gap in normalized RGB error (paired 95% layout interval +0.00954 to +0.01526). Its advantage over the random network’s swap gap was +0.01231 (+0.00954 to +0.01526, rounded). The frozen network had 0.06767 whole-frame error versus 0.05074 for repeating the anchor; persistence minus model was −0.01693 (−0.01955 to −0.01429). The learned weights carried some direction-specific visual information. A generic camera shift remains an untested explanation. No model was fitted to MiniWorld and no navigation score was measured.

The 128 scheduled starts contained 126 distinct layout hashes and shared zero with the eight smoke layouts. This result uses target-game development data. The separate frozen replication is still outstanding. The manifest records the engine, rendering dependencies, exclusions, and per-file digests. The aggregate JSON contains all horizons and native arm stops. Collection used the [Linux CPU workflow](https://github.com/DonIsmaelito/TinyDoom/actions/runs/47470552182) from commit 29fe051fcd5a38494e05868dbb1ab924571e782e, where the decision rule was fixed. Its development ZIP SHA-256 was ee230b624d3ba2769463e33d2f5f959b0e8613b76645d6ecc158887fe7519da7. Scoring ran on macOS arm64 with Python 3.12.0, PyTorch 2.15.0 and NumPy 2.5.5. Regenerate the forks after the workflow artifacts expire. The command-line scorer prints unweighted per-start checks; summarize.py produces the prespecified layout-weighted report.

## Research agent assignment

1. Read [the prespecified rules](DEVELOPMENT.md) and [the aggregate development result](development-summary.json). For an independent replication, collect seeds 30000--30127 using the same collector and scoring commands, substituting fresh paths, first seed 30000 and count 128. Verify the prespecified eight smoke starts before collecting. First compare geometry hashes against the development and smoke manifests (regenerate development with first seed 10000 and count 128 if needed). Report the full fixed schedule and the subset with genuinely new geometry. Require positive paired 95% lower bounds for both five-step swap comparisons on that subset before calling action identity replicated. Print scheduled, prefix-terminal, early-stop, eligible and distinct-layout counts per horizon. Persist per-start CSV, aggregate JSON, environment versions, renderer, commit and all hashes outside Git.
2. To find out what the architecture retained, collect independent training forks (seeds 200000--201023) for a frozen-feature probe. Reserve a layout-disjoint training-only split for regularization. At the instant before the action, compare four representations: RGB pooled to 8x8, trained pooled bottleneck features for each candidate button, identically shaped random features, and pooled pixels of the predicted candidate futures. Use exactly the same starts and actual targets for every probe. The target is left-minus-right displacement from decision 2 to 10 in horizontal engine coordinates. Compare sign accuracy on pairs differing by at least one native forward step (0.15 units), and mean travel regret over all complete pairs, with half credit/expected regret for ties. Use equal-size feature vectors via a fixed train-only projection to 64 dimensions (fit scaling and PCA on training only), identical ridge grids and training-only tuning. Log label counts, tie counts and side balance. Add a readout from actual future video as a privileged check that the target is visible. If only the trained latent readout improves beyond the matched random and predicted-pixel readouts, that is evidence a simple probe can extract movement information that this decoder/readout combination loses. It does not establish that the network maintains a global map.
3. If the agent has compute, run a matched adaptation experiment. Use a fresh sequence collector with one trajectory per seed (100000--100511), uniform random action bursts of length 1--4, up to 96 native steps or termination. Split by canonical layout before extracting windows; exclude any smoke, development or replication geometry. Fix 10% of the remaining layouts by deterministic hash for internal development. Save raw RGB, actions, terminal flags and renderer/version manifest externally. Compare (a) all weights random, (b) Doom encoder only (enc1 through enc3), and (c) full Doom CNN. In every arm initialize the 3-button embedding identically from scratch so full transfer cannot win solely by copying button IDs. Other nontransferred layers have identical initial weights within each seed. Use four-step L1, Adam at 0.0003, batch 32, 1,000 updates and two initializations (17, 29). Pair batches within seeds and compare final checkpoints. Report curves at 100, 300 and 1,000 updates on internal development. Fit and choose settings before testing; use fresh evaluation seeds 40000--40127 for the trained arms. Remove shared layouts by a rule logged before scoring. Screen on a CPU minibatch first. Time 25 updates before scheduling any GPU. Report the budget actually used.
4. Add a training-calibrated horizontal-shift baseline: shift each anchor by an action-dependent signed pixel offset, edge-replicate revealed pixels, and fit offsets on training data only. A win against this baseline asks whether a model predicts more than a generic camera pan. If shifted images match the swap effect, say so. Report changed- and unchanged-pixel MAE and whole-frame MAE as diagnostics. Separate zero-shot and adapted results; evidence for choosing a route or reaching a goal would require a new control experiment.

Return a short methods paragraph, a table of paired differences and intervals, two predetermined example seeds (first two eligible evaluation seeds), one failure case explicitly labeled as selected, actual resource use, and the strongest observation that survived its controls. A zero or negative result answers the question. Keep any newly proposed explanation separate from the observations.
