# Original experiment records

These files preserve the measurements and figures from the original Colab experiment on an NVIDIA A100-SXM4-80GB with Python 3.13.18 and PyTorch 2.14.1+cu130.

| File | Contents |
| --- | --- |
| [comparison.csv](comparison.csv) | Four test scores, parameter counts, training times and inference times from the final table |
| [learning_curves.csv](learning_curves.csv) | Training and validation MSE for 20 epochs per model, at the six-decimal precision shown in the log |
| [loss.png](loss.png) | Original training and validation curves |
| [actions.png](actions.png) | Expert and predicted commands for the shoulders and grippers in test episode 1 |
| [cube_transfer.png](cube_transfer.png) | Six top-camera views of episode 0 from 5.0 to 7.5 seconds |

The original latency measurement used one example, 20 warm-up passes and 200 timed passes with GPU synchronization. It excluded image decoding and loading. Training times include validation. The original state-only data loader also prepared images before the model ignored them. The packaged training script skips image processing for that model.

The [new evaluation](../comparison.csv) runs the original checkpoints on the same five episodes. Its values come from the packaged CPU demo. The original records here remain unchanged when the demo runs.
