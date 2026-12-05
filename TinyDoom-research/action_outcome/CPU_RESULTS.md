# Can the Doom player choose a better opening?

The player is dropped into the middle of a round. It can keep its old policy, try a short left maneuver and give control back, or try the mirror-image maneuver on the right. We ran all three choices from each identical game state. That lets us grade any proposed choice using the real armor pickup that followed, including cases where a new choice spoils a run the old player would have won.

We trained on 2,237 usable starts. Each objective saw the same initialization and the same 1,000 batches of 64 for each of two seeds. The direct model learns pickup and displacement. The auxiliary model also learns distance to the walls in 13 directions from training labels. At choice time both see only four RGB frames. Of 1,200 scheduled development starts, 1,121 reached the choice. The two evaluation blocks contain 560 and 561 usable starts. There were zero identical four-frame hashes or identical seed IDs across splits. The whole study uses one Doom maze.

## Pickups out of the same starts

| Method | Block A (560) | Block B (561) | Total (1,121) |
|---|---:|---:|---:|
| Continue epoch 5 | 212 | 193 | 405 |
| Always turn left | 162 | 159 | 321 |
| Always turn right | 173 | 138 | 311 |
| Best opening in hindsight | 304 | 279 | 583 |
| Direct outcome training (seed 17) | 213 | 192 | 405 |
| Direct outcome training (seed 29) | 211 | 193 | 404 |
| Direct outcome training (two-seed mean) | 213 | 196 | 409 |
| Also train on wall distance (seed 17) | 214 | 200 | 414 |
| Also train on wall distance (seed 29) | 210 | 196 | 406 |
| Also train on wall distance (two-seed mean) | 209 | 197 | 406 |
| Five nearest training views | 199 | 196 | 395 |
| Raw RGB linear readout | 210 | 188 | 398 |
| Doom-trained encoder readout | 207 | 199 | 406 |
| Random encoder, seed 17 | 214 | 191 | 405 |
| Random encoder, seed 29 | 211 | 195 | 406 |
| Random encoder, two-seed mean | 213 | 196 | 409 |
| Observed + imagined pictures | 215 | 197 | 412 |
| Observed + repeated pictures | 210 | 193 | 403 |
| Observed + shifted pictures | 208 | 196 | 404 |

Direct rescued 39 starts and spoiled 35 versus keeping epoch 5. The net paired change was +0.4 points [-1.2, +1.9]. Randomly assigning the same choice frequencies within the same prefix-driver, release and idle cells would average 378.0 pickups, compared with 409 using its own choices.

With wall training rescued 38 starts and spoiled 37 versus keeping epoch 5. The net paired change was +0.1 points [-1.3, +1.6]. Randomly assigning the same choice frequencies within the same prefix-driver, release and idle cells would average 376.7 pickups, compared with 406 using its own choices.

The direct model changed course on 358 starts. For 39, the turn rescued a pickup that continuing would miss. For 35, it spoiled a pickup that continuing would collect. The other 284 changed actions without changing the binary outcome. Of the 178 starts where a different choice could rescue epoch 5, it rescued 39. Four examples (one rescue and one spoiled win per block, first in seed order) reproduced their four-frame anchors, selected choices and all 12 complete action traces and pickup outcomes in independent headless engine replays.

## Can the new models tell which way has more room?

Among 668 starts with a left/right displacement difference of at least eight map units, the old clearance readout picked the farther turn 73.2% of the time, direct training 74.1%, and wall-auxiliary training 75.0%. Average movement sacrificed over all 1018 complete pairs was 5.44, 6.12, and 5.66 map units respectively. The auxiliary minus direct movement accuracy difference was +0.9 points [-2.2, +4.0].

## What did the Doom world model contribute?

Keeping the world model’s visual encoder frozen and fitting a simple pickup readout gave 406 pickups. Its advantage over the mean of two randomly initialized encoders was -0.3 points [-1.3, +0.8]. The direct comparison with pooled RGB was +0.7 points [-0.7, +2.1]. Every readout saw the same training labels.

The second readout saw both the real starting views and six small pictures of potential futures from the frozen forecaster. It gained 24 starts and lost 15 against the same-sized input with repeated pictures. Its paired difference was +0.8 points [-0.3, +1.9] versus repeat and +0.7 points [-0.4, +1.9] versus simply sliding the pictures. Five forward decisions serve as a visual reference for straight motion; the continue arm itself uses the old policy. These auxiliary development tests use the same starts and are not independent replications.

The prespecified direct thresholds were missed for motion and missed for pickup. Pickup required at least five points over both continuing and random turns in **each** block and a positive lower bound for each pooled paired comparison.

The prespecified auxiliary thresholds were missed for motion and missed for pickup. Pickup required at least five points over both continuing and random turns in **each** block and a positive lower bound for each pooled paired comparison.

The prespecified 300-start prospective pickup test therefore stayed unopened.

## Who actually reaches the armor?

On a separate schedule of 100 fresh seeds, 95 reached handoff. All 11 players started from the same native state for each usable seed. A pickup before decision 96 counts under both deadlines. The native column lets the same run continue until armor or the clock runs out. The teacher sees the map and pose. The learned policies see pixels.

| Player | By decision 96 | By native deadline |
|---|---:|---:|
| Scripted exploration | 6 | 11 |
| Map-aware teacher | 67 | 82 |
| Epoch 5 | 31 | 44 |
| Four-frame imitation, seed 0 | 33 | 50 |
| Four-frame imitation, seed 1 | 27 | 36 |
| Continuous history, seed 0 | 33 | 47 |
| Continuous history, seed 1 | 26 | 45 |
| Route supervision, seed 0 | 35 | 47 |
| Route supervision, seed 1 | 38 | 55 |
| Learner-visited supervision, seed 0 | 37 | 52 |
| Learner-visited supervision, seed 1 | 34 | 52 |

With training seed 0, the continuous-history player gained 11 native pickups and lost 14 against its paired four-frame player (-3.2 points [-13.7, +7.4]).

With training seed 1, the continuous-history player gained 19 native pickups and lost 10 against its paired four-frame player (+9.5 points [-1.1, +21.1]).

Across the whole round, at least one of the nine learned players reached armor on 75 starts. That total uses hindsight to choose a different player for each start. The teacher solved 8 starts where every learned player failed, and a learned player solved 1 where the teacher failed. Extra time and player variety address different subsets of failures.

Earlier project experiments also tested sparse-reward PPO from scratch and with Doom features. Both missed the greedy development goal. The earlier recovery-continuation model missed its gate as well. Their weights were absent from the supplied policy snapshot, so this fresh panel covers the nine available playing checkpoints. The earlier Atari experiments tested adaptation after further training. The fresh MiniWorld experiment tests immediate reuse of frozen visual predictors.

## Can four learned players combine their decisions?

This separate prospective test followed the first 95-start panel. At every decision, all four follow-up players saw the same rolling four frames. They averaged their action probabilities, then pressed one button. We fixed the rule and the primary single-player reference before evaluating 100 new starts. 97 reached handoff.

| Player | By decision 96 | By native deadline |
|---|---:|---:|
| Equal probability vote | 43 | 63 |
| Original epoch 5 | 38 | 48 |
| Route supervision, seed 0 | 41 | 58 |
| Route supervision, seed 1 (frozen reference) | 40 | 55 |
| Learner-visited supervision, seed 0 | 44 | 64 |
| Learner-visited supervision, seed 1 | 38 | 59 |
| Pick one component at random for the whole round (expected) | 40.75 | 59 |

At the native deadline the vote gained 13 starts and lost 5 against the frozen reference. Its paired difference was +8.2 percentage points (95% interval [+0.0, +16.5]). Against a uniformly chosen single component, the difference was +4.1 points (interval [-1.0, +9.0]). The vote missed its prospective threshold. Against epoch 5 the vote gained 22 and lost seven, a net +15.5 points (paired interval [+5.2, +25.8]). The highest single on the new panel was learner-visited seed 0 at 64 pickups. Each vote requires four policy evaluations. The test is specific to one map and this intervention schedule.

## Reproduction

CPU_BENCHMARK.md gives the commands. SELECTOR_CONTROLS.md specifies the secondary tests. The cpu-results directory contains full aggregate metrics, denominators and intervals. Four full fits ran on the laptop’s Apple M2 CPU (macOS 26.5.2, Python 3.12.0, PyTorch 2.15.0, NumPy 2.5.5, ViZDoom 1.3.3). The conditional test, when earned, uses a disjoint 300-seed schedule. All active controllers ran in disposable headless games. The laptop kiosk and the earlier confirmation stayed outside this study.
