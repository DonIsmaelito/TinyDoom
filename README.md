# Can a Doom Companion Pick Up Where You Left Off?

TinyDoom began with a question I had while watching my father play Doom. If he let go of the keys halfway down a hallway, could a model take over and find the armor? I tested that handoff in ViZDoom's *My Way Home* maze. The player sees the game screen and can walk forward, turn left or turn right. Finding the armor before the round ends counts as a win.

[Read the paper](paper/TinyDoom.pdf) · [Watch a single player's run](spectator/learner-0.mp4) · [Inspect its replay](spectator/replay.json)

## Watch four players take over

[![Four ViZDoom views from the same handoff. Epoch 5 turns in place while Learner-0 and the map-aware teacher reach the armor.](spectator/comparison/handoff-preview.gif)](spectator/comparison/handoffs.mp4?raw=1)

The full video follows two handoffs. In the first, Epoch 5 finds the armor in 2.63 seconds, just ahead of Learner-0. At **0:29**, they start again facing a wall. This time Epoch 5 spends the whole round turning on the same spot. Learner-0 reaches the armor in 9.86 seconds. The small trail beside each view shows the difference between looking around and actually moving.

[Watch or download *Who finds the armor?* (1:33, MP4)](spectator/comparison/handoffs.mp4?raw=1) · [See all four videos and the replay evidence](spectator/comparison/README.md)

## What can the player see?

ViZDoom lets me replay the same starting position and try a different button. Each decision lasts four game ticks. For the image model, I resized each screenshot to 64 × 64 RGB and kept whole rounds together when I split the data. The paper's forecasting experiment used 256 training rounds, 12 validation rounds and 24 reserved test rounds.

![Real game frames and CNN predictions at the start and after one, five and ten decisions](docs/doom-rollout.png)

Both rows start with the same view. The top row shows what the engine rendered after five right turns followed by five forward moves. The bottom row shows what the CNN drew when it had to use its previous drawing as its next input. [Source frames](paper) · [Replayable browser examples](demo/episodes)

## How does it decide what to do?

I first trained a CNN and a ConvGRU to predict the next picture given a button press. That tells me what a turn might look like. To learn which button to press, a separate player watched a teacher that knew the map. Learner-0 also practiced on positions an earlier player reached. A third experiment asked a narrower question at handoff. Given four screenshots, should the player keep going, try a short left maneuver, or try the same maneuver to the right?

| Experiment | Code | Trained models and data |
| --- | --- | --- |
| Predict the next view | [CNN and ConvGRU](model.py) and [training](train.py) | [Browser models](demo/models), [four-step CNN](TinyDoom-research/results/training/cnn-k4-30ep-seed0-cont-v1/weights-only.pt) |
| Play after handoff | [Player training](TinyDoom-research/live_handoff/branch_policy) and [engine benchmark](TinyDoom-research/live_handoff/benchmark) | [Learner-0 and paired players](TinyDoom-research/results/live-policy-supervision-paired-v1), [replay fixtures](TinyDoom-research/live_handoff/benchmark/fixtures) |
| Choose an opening | [Selector training and evaluation](TinyDoom-research/action_outcome) | [Four fitted selectors](models/selection), [versioned dataset and baseline weights](https://github.com/DonIsmaelito/TinyDoom/releases/tag/action-outcome-inputs-v1) |
| Try another maze | [MiniWorld transfer experiment](TinyDoom-research/miniworld_transfer) | [Matched measurements](TinyDoom-research/miniworld_transfer/matched-results), [replication report](paper/sources/miniworld-frozen-transfer-results.pdf) |

## What happened?

| Question | Result |
| --- | --- |
| Can the model draw ten moves ahead? | On 2,112 windows from 24 reserved Doom rounds, the four-step CNN had mean absolute pixel error of 0.08109. Repeating the last real picture gave 0.10514. RGB values run from 0 to 1. |
| Can it take over and finish? | Learner-0 found the armor on 64 of 97 fresh simulated handoffs. The earlier imitation player finished 48 of those same starts. |
| When should it change the opening? | The direct selector finished 409 of 1,121 starts. Continuing with the earlier player finished 405. Changing the opening rescued 39 runs and spoiled 35. That fell short of the threshold for testing it on fresh starts. |
| Does a Doom turn look familiar in MiniWorld? | Five decisions ahead, the frozen CNN distinguished left from right. Sliding the starting picture sideways still gave lower pixel error, 0.03740 versus 0.06787. |

The 97-start test follows a player through the rest of a round. The 1,121-start comparison gives each opening 96 decisions. They answer different questions. Both use simulated handoffs in one Doom maze. [Pickup results and paired comparisons](TinyDoom-research/action_outcome/CPU_RESULTS.md) · [Forecast comparisons](TinyDoom-research/miniworld_transfer/MATCHED_RESULTS.md) · [Original forecasting test](TinyDoom-research/results/trained-doom-confirmation-v1.json) · [Machine-readable handoff results](TinyDoom-research/action_outcome/cpu-results)

## Try it

To compare the two original forecasters in a browser, run this from the repository root and open <http://localhost:8000>. The models, sample episodes and browser runtime are included.

```sh
python3 -m http.server 8000 --directory demo
```

To watch the trained player in the actual engine, set up Python 3.12 and run the spectator. The verification command replays seed 617000 and compares the pickup and every button press with the published trace. The interactive window also lets you try the next seed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python spectator/spectator.py --verify
python spectator/spectator.py
```

The [original research snapshot](research-archive) preserves the source, fitted weights, data fingerprints and per-run evidence at the exact revision used for the policy comparisons. The [pipeline guide](docs/pipeline.md) covers collecting a small dataset, training the original forecasters and evaluating them. The [matched CPU protocol](TinyDoom-research/action_outcome/CPU_BENCHMARK.md) explains the larger handoff study. The [paper source](paper/main.tex) and [bibliography](paper/references.bib) sit beside the PDF. To edit the source and render from the browser, run the command below with pdfLaTeX, BibTeX and Poppler on your path, then open <http://127.0.0.1:8765>.

```sh
python3 paper_editor/server.py --paper paper
```
