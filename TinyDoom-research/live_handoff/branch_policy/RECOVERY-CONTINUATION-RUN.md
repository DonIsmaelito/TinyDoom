# Running and auditing the matched recovery continuation

The [locked protocol](recovery-continuation-protocol.md) compares two continuations of the same epoch-5 pixel policy. The treatment replaces 16 of each 128 labeled route examples with replay-verified action labels from recovery traces. The control leaves those slots as ordinary route examples; the other 112 positions and the optimizer are matched. The final step is the only eligible checkpoint in each arm.

From the workspace root, define the source and output paths:

```sh
code=TinyDoom-research/live_handoff/branch_policy
prep=TinyDoom-research/results/live-policy-recovery-prep-v1
out=TinyDoom-research/results/live-policy-recovery-continuation-v1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
```

Training runs on one NVIDIA L4, with ViZDoom 1.3.3 installed for input provenance verification. For an authorized rerun, choose a new output directory and run `python -u "$code/train_recovery_continuation.py" "$prep" "$out"` before scoring. The trainer verifies source and data seals, independently regenerates the batch index schedule, and requires a finite real CUDA smoke update with a lossless CPU weight reload. Both full arms then restart from the pinned weights with fresh optimizers. The freeze file records only the final weights and their SHA-256 hashes.

The authorized score command was `CUDA_VISIBLE_DEVICES='' python -u "$code/score_recovery_continuation.py" "$out"`. It uses the CPU on the L4 host (x86-64, eight vCPUs, one Torch thread). It checks the freeze, records each scheduled fixture once, and replays usable fixtures independently for each policy. It writes the planned status denominators, matched per-anchor outcomes, per-driver pickup counts, paired discordances and paired percentile intervals. The development fixtures already exist for this run; do not rerun the scorer on them or use them as a new holdout.

Audit the saved run without running CUDA updates or opening more ViZDoom episodes:

```sh
CUDA_VISIBLE_DEVICES='' python -u "$code/audit_recovery_continuation.py" "$out"
```

The [[file:TinyDoom-research/results/live-policy-recovery-continuation-v1/freeze.json:checkpoint freeze]], [[file:TinyDoom-research/results/live-policy-recovery-continuation-v1/paired-scores.json:paired per-anchor scores]] and [[file:TinyDoom-research/results/live-policy-recovery-continuation-v1/summary.json:development summary]] preserve the comparison. The [[claim:C-c55a12a83d0f:training history]] tracks finite updates. Its two monitoring views were created, but fresh snapshots were unavailable for visual inspection.
