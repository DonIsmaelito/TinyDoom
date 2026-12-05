# Live Doom handoff

Play the real ViZDoom **My Way Home** scenario. A scripted driver can take over after inactivity; the next movement key gives the player control. The optional TinyDoom checkpoint previews frames and does not choose actions.

Install the [repository dependencies](../../README.md#setup). On a graphical desktop with Tkinter, run from the repository root:

```sh
python TinyDoom-research/live_handoff/live_handoff.py --minutes 60 --idle 8
```

Click the game panel and use **W/A/D** or the arrow keys. Check **Enable scripted idle driver** to allow takeover. Holding a key keeps human control. Switching applications pauses the game; **Escape** closes it. Finished rounds restart automatically.

To enable the prediction panel, pass `--checkpoint /path/to/best.pt` with the separately shared `cnn-k4-30ep-seed0-cont-v1` epoch-17 checkpoint. The SHA-256 is checked before loading; weights are not in Git. On 2,112 held-out windows from 24 My Way Home episodes, step-10 normalized RGB MAE was 0.08109 versus 0.08443 for the original four-step checkpoint. This measures prediction given recorded actions, not the ability to choose actions.

## Headless checks

```sh
python TinyDoom-research/live_handoff/live_handoff.py --smoke
python TinyDoom-research/live_handoff/rehearse_hour.py
```

Add `--checkpoint /path/to/best.pt` to the smoke command to exercise CPU inference as well. The rehearsal uses a virtual clock and the real engine. It does not replace a full-hour keyboard and display rehearsal on the demo machine.

## Shadow rehearsal

Put the separately supplied epoch-5 `selected.pt` at `TinyDoom-research/results/live-policy-e185e43/selected.pt`. The file is SHA-256 checked and is not committed. The original frame preview checkpoint is optional.

```sh
B=TinyDoom-research/live_handoff
python "$B/test_shadow_mode.py"
python "$B/rehearse_shadow.py" --seconds 15 --output shadow-headless.json
python "$B/live_handoff.py" --minutes 2 --idle 8 --shadow-log shadow-smoke.json
```

The last command needs the actual desktop. Click the game, enable the scripted driver, and verify idle takeover, human reclaim with a short tap, a held key, and focus loss and return. Confirm the status says **SHADOW: OBSERVE ONLY**. The model proposes moves but does not play. If the short check passes, repeat with `--minutes 60 --shadow-log shadow-session.json`. The logs are aggregate counts and timings only, written at exit. Do not commit them or record visitor inputs. Callback timing excludes rendering and keyboard-to-screen latency.

## Next task

Start with the [Codex benchmark brief](codex-policy-environment-prompt.md). It specifies how to evaluate learned control after mid-round handoff without opening the confirmation data or duplicating GPU training.
