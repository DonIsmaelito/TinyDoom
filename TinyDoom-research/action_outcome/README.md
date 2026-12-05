# TinyDoom action outcome pilot

The full matched CPU study is in [CPU_RESULTS.md](CPU_RESULTS.md), with [reproduction commands](CPU_BENCHMARK.md), [secondary comparison protocols](SELECTOR_CONTROLS.md) and [aggregate scores](cpu-results). The original pilot specification follows.

Determine whether four RGB frames at handoff can predict the consequences of continuing epoch 5, turning left twice then walking forward six decisions, or doing the same to the right. Both recovery options return to epoch 5 after decision eight. All choices have the same 96-decision budget. The prepared corpus contains 2,237 usable training handoffs and two evaluation groups of 560 and 561. Each group has all three real engine outcomes for each starting picture. CPU_EVIDENCE.txt explains the collection and its gate. RESEARCH_PROMPT.md is the assignment.

## Before attaching a GPU

Run these commands from this directory with Python 3.12, NumPy, Pillow and PyTorch. The CPU checks used Python 3.12.0, NumPy 2.5.5, Pillow 13.0.0 and PyTorch 2.15.0. Use a CUDA-enabled PyTorch environment for the paid step and record its actual versions. The pilot reads saved simulator outcomes and runs independently of ViZDoom, the original teacher, and the Qualia service.

```sh
export R="${TMPDIR:-/tmp}/tinydoom-action-outcome"
mkdir -p "$R"
python fetch_inputs.py "$R/pilot-inputs.zip"
python pilot.py prepare --archive "$R/pilot-inputs.zip" --inputs "$R/inputs" --out "$R/baseline"
python pilot.py smoke --inputs "$R/inputs" --out "$R/smoke"
```

Use a persistent external volume for R on rented hardware. If moving from a CPU machine to a GPU machine, copy inputs and baseline to that volume first. Each output directory is new for its invocation. A supplied copy of the verified pilot archive can also be used with prepare. The archive includes the frozen SQLite corpus and the two 16×16 clearance encoders. Its SHA-256 is `b9e72a19b12df73484b1a30b656e148bd61c6bf559266b25edb01672b1ddf6f8`. Only checksums, source code and aggregate evidence belong in Git.

The prepare command pins each input file, checks the four-frame hashes and refits the old CPU readout using complete **training** forks. Each frozen clearance encoder sees the last RGB frame, downsampled to 16×16. Its six differences between opposite rays feed an RMS-scaled, zero-intercept ridge estimate of left-minus-right travel. The two independent estimates are averaged. The smoke command exercises training, checkpoint reload and scoring on 32 training starts. It generates disposable outputs.

## One GPU allocation

Record the original reservation start in Unix seconds. Set the provider shutdown limit to two hours. The CLI deadline checks the training loop; releasing the machine remains the operator's responsibility. Start with 1,000 AdamW updates per fit, batch 64, learning rate 0.001. Use the short timing command to project the cost of all four fits before committing to a step count. If setup delays or throughput require a reduction, fix one lower count for all fits before scoring.

```sh
# Set RESERVATION_START_UNIX to the timestamp from the provider's allocation record.
: "${RESERVATION_START_UNIX:?Set the provider start timestamp in Unix seconds}"
export DEADLINE=$((RESERVATION_START_UNIX + 7200))
python pilot.py timing --inputs "$R/inputs" --out "$R/timing" --deadline "$DEADLINE"
python pilot.py train --inputs "$R/inputs" --out "$R/models" --deadline "$DEADLINE" --steps 1000
```

Release the GPU and run the following on CPU with the saved artifacts.

```sh
python pilot.py score --inputs "$R/inputs" --models "$R/models" --baseline "$R/baseline/baseline.npy" --out "$R/report"
```

## Fixed comparison

The direct and auxiliary models have identical encoders, three fixed candidate output slots, and the same three heads. Both train on pickup binary cross-entropy and masked Smooth L1 travel loss (distances divided by 192). The auxiliary fit adds unit-weight Smooth L1 on the 13 normalized wall rays. The direct fit gives that head zero supervision. Starting weights and the sequence of sampled handoffs match between objectives within each initialization. Realized future actions, pose, route cost, wall labels and prefix metadata never enter inference. Early engine endings retain their pickup labels. Missing eight-decision motion labels carry zero movement loss.

Final-update evaluation reports each initialization and the mean of their output probabilities and distance estimates. The primary comparison uses the two-seed ensemble. Movement rank accuracy uses complete left/right travel differences of at least eight units. Regret is actual travel lost over all complete pairs. A tied motion prediction receives half credit and expected coin-flip regret. Pickup selection uses the largest predicted probability with ties resolved in continue/left/right order. On discordant starts the pairwise pickup score averages the non-tied outcome comparisons within each start. Intervals resample whole starts, preserving the pairing and seed ensemble. The CPU clearance baseline estimates only motion.

A movement win requires at least five percentage points higher material rank accuracy than the refitted CPU baseline in each block, a pooled paired 95% lower bound above zero, and at least 10% lower pooled regret. Credit the auxiliary objective for a movement win only if its paired advantage over direct also has a positive pooled lower bound. For navigation, require at least five points more native pickups than both continuing and the matched random direction in both blocks and positive pooled paired lower bounds against both controls. An offline win earns a new paired simulator evaluation on untouched starts. These thresholds refer to this one map.

Save completed.json, metrics.json, predictions.csv, four final checkpoints, baseline coefficients, the tested commit and actual billed GPU time. Explain any local changes and label an incomplete allocation explicitly. CSV rows are synthetic starts. The original experiment holdouts remain closed.
