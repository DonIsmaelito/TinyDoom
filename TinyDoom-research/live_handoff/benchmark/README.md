# Mid-round policy handoff

This CPU benchmark measures whether a controller can finish an already running **ViZDoom My Way Home** episode. Each controller takes over from the same recorded inputs, four real RGB frames and remaining engine time. The seven usable anchors are development checks. Their scores should stay separate from policy training and future confirmation results.

## Run from the repository root

Use Python 3.12 and the repository's pinned dependencies. The benchmark uses the existing collector for engine setup and frame resizing. Its import of the repository dataset module also imports PyTorch.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
B=TinyDoom-research/live_handoff/benchmark
python -m pytest -q "$B/test_benchmark.py"
python "$B/evaluate_policy.py" --cap 96 --output /tmp/tinydoom-baselines.json
```

For a CPU-trained policy, expose a zero-argument factory such as `make_policy()` in an importable Python module. The factory returns a callable accepting one NumPy `uint8[4,64,64,3]` array, oldest frame first. Return one integer per call: 0 forward, 1 turn left, or 2 turn right. A single-frame policy can use `history[-1]`. Initialize recurrent state in the factory, which runs once per handoff. Load CPU weights once in the module, perform CPU inference in the callback and set the model to evaluation mode.

```sh
# With my_policy.py in the current directory
PYTHONPATH=. python "$B/evaluate_policy.py" --policy my_policy:make_policy --cap 96 --output /tmp/policy-dev.json
```

For direct interaction, `with replay(row, FIXTURE.parent) as game` starts a fresh engine and returns it at the verified takeover. `game.history()` returns a copy of the pixel history. `game.step(action)` advances one decision and returns the original reward. Stop when `game.end` is set or your decision budget expires. Terminal states have no next observation. The evaluator keeps pose, seed, time, rewards and goal checks outside the policy callback.

## Frozen development fixtures

[The manifest](fixtures/manifest.json) lists every planned candidate, exact button vectors from the first playable state, policy and seed provenance, release motion, requested idle delay, observed engine time, remaining tics and outcome. Each usable anchor has a lossless PNG containing four vertically stacked RGB frames and a SHA-256 of its final frame. The [manifest checksum](fixtures/manifest.sha256) is `f552c14758c6a718a27d0aed32970ecb82bf86eb08f07c1beaed889ffcaa55d6`.

| Seed | Prefix driver | Release decision | Idle decisions actually played | Result at takeover |
| --- | --- | ---: | ---: | --- |
| 74001 | MixedPolicy | 8 | 0 | Turning right, 2,068 tics left |
| 74002 | Uniform random | 24 | 70 | 1,724 tics left |
| 74003 | MixedPolicy, first observed blocked forward after warmup | 25 | 0 | Wall-blocked, 2,000 tics left |
| 74004 | Uniform random | 180 | 0 | Wall-blocked, 1,380 tics left |
| 74005 | MixedPolicy | 320 | 70 | 540 tics left |
| 74006 | Uniform random | 490 | 35 of 70 | Engine timeout during the delay |
| 74101 | MixedPolicy | 520 | 0 | 20 tics left |
| 74102 | MixedPolicy | 450 | 0 | 300 tics left |

All prefixes are synthetic player inputs recorded in the real engine. Both random and scripted drivers use NumPy's seeded generator. The last two seeds also supply the negative and positive scoring checks. Seed 74102 was selected after observing a scripted goal. This small development sample is intentionally enriched for diagnosis. It does not estimate a population success rate.

The recording plan in `record.py` fixes the idle subset before the drive. The kiosk's focused, synchronous clock gives 35 tics/second, four tics/decision and 70 explicit `[0,0,0]` decisions for eight seconds without input. A focus pause advances zero engine tics. The first engine state is at tic 10 and the scenario grants 2,100 playable tics. The evaluator never starts the next round automatically. Preprocessing uses the kiosk's 320×240 RGB24 buffer and Pillow BOX resize to 64×64.

To audit or reproduce without touching the frozen files, create a new directory. On the verified macOS arm64 installation, regeneration produced byte-identical files. Run the replay tests on the target training machine before interpreting its scores. A replay mismatch must remain visible as a failure.

```sh
OUT=$(mktemp -d)
python "$B/record.py" "$OUT/fixtures"
diff -rq "$B/fixtures" "$OUT/fixtures"
```

A future visitor capture can use the same manifest schema in a separate directory and pass `--manifest path/to/manifest.json`. Set `source` to the actual provenance, supply an optional stable string `id` for the recording, and retain the exact first-round seed, full button vectors including idle, release index and motion, and elapsed idle decisions. Match the PNG and timing fields to observations saved during the actual visit. If recording begins after an automatic round restart, capture enough initialization history to reproduce that round before importing it. The current loader supports first-round initialization. Publish a matching checksum alongside the manifest and keep terminal and failed recordings in the counts.

**Reserved for future confirmation only:** seeds 75000–75099. The recorder and tests use only the eight listed development seeds. The world-model experiment range 20261201–20261206 is excluded.

## Scoring and checks

Each decision holds the kiosk button vector for four tics, ending early if the engine ends. Substepping counts exact elapsed tics even when the map clock resets at exit. The scenario's armor pickup gives +1 and the living reward is −0.0001 per tic. The evaluator watches engine armor to mark the pickup tic and sums raw engine rewards, including the final partial decision. On seed 74102 the scripted comparator collected armor after 28 tics and exited after 29, with return 0.9971. On seed 74101 the no-op comparator timed out after 20 tics with return −0.002 and zero armor.

Each result includes pickup success, tics to pickup if reached, elapsed tics to stopping, raw post-handoff return, and the stopping reason. Engine timeout, other terminal state, normal goal exit, and evaluator cap are distinct. A cap can fall between pickup and exit, so the pickup flag is independent of the stopping reason. Decision latency is the per-anchor median and 95th percentile in microseconds around action selection on this CPU. It excludes history preparation, replay, engine stepping, blocked-movement feedback, model loading, and UI time.

[Baseline results](baselines.json) use a common cap of 96 decisions, identical anchors and fresh policy state. The privilege-labeled scripted driver uses real pose displacement to detect blocked forward steps, as in the kiosk. Uniform random uses only a seeded RNG. No-op always sends empty buttons through the evaluator. The two stochastic comparators start their RNG at engine seed + 100000.

| Policy | Goals | Engine timeouts | Evaluator caps |
| --- | ---: | ---: | ---: |
| Scripted, privileged | 1 | 1 | 5 |
| Uniform random | 2 | 1 | 4 |
| No-op | 0 | 2 | 5 |

Seven anchors passed replay. One timed out during idle, zero ended before release and zero failed replay verification. Tests compare the kiosk's native four-tic action call to the evaluator, verify the four original frames byte-for-byte, check real goal and timeout traces, and exercise corrupt input, manifest and frame rejection.
