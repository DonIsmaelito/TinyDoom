# What a turn looks like to the frozen models

We replayed three futures from the same picture. One walked straight ahead. The other two turned in opposite directions and then walked forward. A network that understands which button was pressed should draw a picture closer to the corresponding real future than to the opposite one. The swap gap measures this increase in error when the real left and right views are exchanged. Whole-image mean absolute error (MAE) uses all three futures, with RGB channels scaled from zero to one.

Both games use the same two original frozen Doom exports (CNN epoch 50 and ConvGRU epoch 49). The recurrent model receives its preceding three real frames and actions before the shared anchor. The cold GRU has identical weights and starts at the anchor with zero hidden state. The ensemble averages the pictures from two independent rollouts. Doom also includes the later epoch-17 CNN trained on a four-decision prediction loss. No models learned on these test starts.

The primary comparison is five decisions ahead. Confidence intervals are paired bootstrap intervals over Doom starts or unique MiniWorld layouts. All horizons are in the machine-readable summaries. Each game has its own native turning speed and calibration. Compare predictors within each game. MiniWorld averages layouts equally.

## Doom

Horizons 1, 5 and 10 had 127, 127 and 127 complete starts out of 128 scheduled. The separate Doom camera calibration used 64 scheduled starts and chose shift sizes [7, 12, 12] pixels at the three horizons.

| Frozen predictor | MAE at 1 | MAE at 5 | MAE at 10 | Swap gap at 5 |
|---|---:|---:|---:|---:|
| Repeat last picture | 0.05875 | 0.08576 | 0.09462 | 0.00000 |
| Slide picture sideways | 0.04805 | 0.07755 | 0.08794 | 0.02102 |
| Original CNN | 0.04582 | 0.07265 | 0.08880 | 0.01756 |
| GRU with history | 0.04055 | 0.07747 | 0.09538 | 0.01658 |
| Same GRU, empty memory | 0.04804 | 0.07612 | 0.09459 | 0.01675 |
| Original CNN and GRU average | 0.04128 | 0.07289 | 0.08931 | 0.01725 |
| Later four-step CNN | 0.04559 | 0.06885 | 0.07776 | 0.01648 |

On the very same GRU, adding its real history changed five-step image error by +0.00134 [-0.00155, +0.00452], and the swap gap by -0.00017 [-0.00292, +0.00248]. Lower image error and higher swap gap are favorable.

## MiniWorld

Horizons 1, 5 and 10 had 125, 125 and 125 complete starts out of 128 scheduled. These represent 124 unique layouts at decision five. All three branches were replayed for consistency.

| Frozen predictor | MAE at 1 | MAE at 5 | MAE at 10 | Swap gap at 5 |
|---|---:|---:|---:|---:|
| Repeat last picture | 0.03972 | 0.04965 | 0.05165 | 0.00000 |
| Slide picture sideways | 0.02917 | 0.03714 | 0.04087 | 0.02860 |
| Original CNN | 0.03538 | 0.04906 | 0.06003 | 0.01349 |
| GRU with history | 0.03639 | 0.05605 | 0.07565 | 0.01234 |
| Same GRU, empty memory | 0.03463 | 0.05355 | 0.07214 | 0.01357 |
| Original CNN and GRU average | 0.03489 | 0.05032 | 0.06416 | 0.01279 |

On the very same GRU, adding its real history changed five-step image error by +0.00250 [+0.00164, +0.00338], and the swap gap by -0.00123 [-0.00237, -0.00010]. Lower image error and higher swap gap are favorable.

The importance of recent history changed with the question asked. On Doom the very next picture improved when the GRU saw its history. Five decisions later, the interval for the same comparison covered zero. At five and ten decisions, the later four-step CNN drew the closest Doom futures of the models here. In MiniWorld the fixed camera shift drew the closest pictures and separated left from right more strongly than either original network. A model might draw the texture moving in the right direction and still miss what lies around the corner.

## Reproduction

HISTORY.md specifies the sample, input order, alignment and uncertainty calculation. The MiniWorld run used Ubuntu 22.04 on GitHub Actions, Python 3.11, MiniWorld 2.1.0, Gymnasium 0.29.1, NumPy 1.26.4, ONNX Runtime 1.20.1 and the CPU execution provider. The Doom run used a local Apple M2 CPU, macOS 26.5.2, Python 3.12.0, PyTorch 2.15.0, NumPy 2.5.5, ONNX Runtime 1.20.1 and ViZDoom 1.3.3. The new export scorer reproduced 31 saved forecast windows per model (max MAE discrepancy below 0.00000003). [MiniWorld CPU run](https://github.com/DonIsmaelito/TinyDoom/actions/runs/47478118675)
