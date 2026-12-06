# Watch the TinyDoom handoffs

[![Four simultaneous ViZDoom views, each with its own clock and movement trail](handoff-preview.jpg)](handoffs.mp4)

Start with **Who finds the armor?** Four controllers get the same hallway, the same facing direction and the same time left on the clock. At 0:10 they take over after eight seconds of simulated inactivity. At 0:29 they start again facing a wall. Watch the upper-left player. You can see the doorway go by again and again while its trail stays on the starting dot.

| Play | What to watch for |
| --- | --- |
| [Who finds the armor? · 1:33](handoffs.mp4) | Epoch 5 and Learner-0 choose from game images. The scripted explorer follows rules and senses blocked movement. The teacher knows the maze and its position. Each clock freezes at pickup or timeout. |
| [All 11 controllers · 0:31](controller-panel.mp4) | A third start puts all nine learned checkpoints and both references on screen. The script gets there first in 2.77 seconds. The final scorecard shows how often each controller finished across all 95 usable starts. |
| [One turn can change the outcome · 0:44](opening-choices.mp4) | Replay three possible openings from each of two saved handoffs. A right opening rescues the first run. On the second, both selectors pick left and give up a pickup that Epoch 5 would have made. |
| [What the world models see · 0:25](world-models.mp4) | The engine makes two left turns and walks forward, then replays the same start with two right turns. The original CNN, ConvGRU and four-step CNN draw the views they expect for those moves. The edit slows down ten decisions so their drawings are easy to compare. |

## Reading the clocks

The handoffs come from reproducible simulator runs. The footage uses ViZDoom's clock of 35 ticks per game second. A controller can choose a new action every four ticks. A pickup registers on the first tick where the armor counter rises. A panel then holds the last relevant view so the other players can finish. The trail is drawn afterward from recorded positions. The two pixel policies in the main film received only the four game images.

The two featured races use the round's own deadline. In the first, Epoch 5, Learner-0 and the teacher all find the armor within three seconds. The explorer finds it at 13.09 seconds. In the second, the teacher takes 7.54 seconds and Learner-0 takes 9.86. Epoch 5 spends all 461 decisions turning in place. The explorer keeps moving, and both reach the 52.69-second timeout.

The opening-choice experiment has a different finish line. Each branch gets up to 96 decisions, about 10.97 game seconds. It starts with normal Epoch 5 play or a short left or right maneuver, then continues with Epoch 5. The first saved rescue and first spoiled win from the second development block illustrate how one choice can help or hurt. Across both blocks, the direct selector rescued 39 pickups and lost 35 compared with continuing. [Full experiment results](../../TinyDoom-research/action_outcome/CPU_RESULTS.md)

## Reproduce the films

Use the project's Python environment with ViZDoom 1.3.3 and FFmpeg on your path. For the controller films, first prepare the archived research checkout and its nested benchmark checkout as described in the [matched CPU protocol](../../TinyDoom-research/action_outcome/CPU_BENCHMARK.md). Set the shell variable HANDOFF_ROOT to that research checkout. The capture command uses the small reference file beside this guide to replay just the 19 filmed controller runs. Run these commands from the repository root.

~~~sh
V=spectator/comparison
SUMMARY=TinyDoom-research/action_outcome/cpu-results/policy-panel.json
OUT=$(mktemp -d)
python "$V/capture_panel.py" --research "$HANDOFF_ROOT" --output "$OUT/captures"
python "$V/render_handoffs.py" "$OUT/captures" "$SUMMARY" "$OUT/handoffs.mp4"
python "$V/render_atlas.py" "$OUT/captures" "$SUMMARY" "$OUT/controller-panel.mp4"
python "$V/render_openings.py" --output "$OUT/opening-choices.mp4"
python "$V/render_forecasts.py" --output "$OUT/world-models.mp4"
~~~

The capture tool checks the starting views, checkpoint hashes, button sequences and pickup or timeout for each filmed run. The visual editors synchronize the panels using those engine ticks. The opening-choice editor can replay the saved buttons directly from its evidence file. Each selector’s original predictions and model hashes are recorded there. The forecasts use the three public checkpoints on a fresh illustration seed, 610051. Each left or right branch was replayed twice in the engine.

[Controller replay evidence](panel-evidence.json) · [Full synthetic button and position traces, compressed JSON](controller-traces.json.gz) · [Opening-choice replay evidence](opening-evidence.json) · [95-handoff scorecard](../../TinyDoom-research/action_outcome/cpu-results/policy-panel.json)
