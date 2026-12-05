# Recovery continuation preparation

The locked test is in [recovery-continuation-protocol.md](recovery-continuation-protocol.md). Preparation uses CPU only and does not create the 78300–78339 evaluation fixtures. From the workspace root, with ViZDoom, Pillow, NumPy, PyTorch, tqdm and Qualia available:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
code=TinyDoom-research/live_handoff/branch_policy
scratch=$(mktemp -d)
python -u "$code/collect_recovery_continuation.py" "$scratch/try" --smoke
python -u "$code/verify_recovery_continuation.py" "$scratch/try" --smoke
rm -r "$scratch"

# Use a new directory; the collector refuses to overwrite one.
out=TinyDoom-research/results/live-policy-recovery-prep-reproduction
python -u "$code/collect_recovery_continuation.py" "$out"
python -u "$code/smoke_recovery_continuation.py" "$out"
```

The final command first replays the saved traces in fresh engines, then loads the route training split and the verified successful recovery examples into matched CPU batches and runs the original weights under inference mode. A failed gate returns nonzero; do not train. `verified-recovery.json` seals the eligible prefixes of the audited label files. `consumer-smoke.json` ties the batch consumer and checkpoint to that seal. `--publish` on the smoke command is only for the first full evidence publication, because the canonical table uses fixed seed row IDs. Independent reproduction should omit it.

For a subsequent trainer, reuse `load_route`, `load_recovery`, `matched_indices`, and `make_batch` in `recovery_batches.py`. Always check the frozen hashes, smoke record, and protocol before starting. Use separate fresh optimizer state for each arm and persist each final checkpoint and its SHA-256 before opening the evaluation population. The prep tools do not train any policy or implement the development scorer.

For budgeting only, the prior L4 run's recorded wall time was about 112 seconds for 750 updates with additional evaluation and I/O. Scaling that total to 512 updates gives about 76 seconds before allowing for differences in staging, batching and job startup. Budget one L4 for 2–5 active minutes for the two arms combined (about $0.04–$0.10 at $1.16/hour); evaluation is CPU-only. This is an estimate, not a continuation runtime measurement. If a separate GPU remains billed during a 15-minute idle timeout, that would add up to $0.29 at the same rate.
