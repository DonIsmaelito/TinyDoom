# Original experiment archive

The policy comparisons were run against research revision `ada799a96aff23bab386398cdab2d7989081ac47`. This snapshot includes the training and evaluation code, data fingerprints, checkpoint manifests, fitted models and per-run evidence at their original paths. It also preserves the Git history needed by benchmark scripts that check their own revision.

From the repository root, run the following commands to assemble the 18 MiB archive, check its SHA-256 and inspect the original evidence index.

```sh
python3 research-archive/restore.py
git bundle verify research-archive/tinydoom-research-handoff.bundle
git fetch research-archive/tinydoom-research-handoff.bundle refs/heads/qualia/research-handoff-2026-12
git show ada799a96aff:TinyDoom-research/EVIDENCE.md
```

The [CPU benchmark guide](../TinyDoom-research/action_outcome/CPU_BENCHMARK.md) uses this snapshot to reproduce the policy panel. For the paper's forecasting weights, handoff policies and aggregate results, see the [project overview](../README.md).
