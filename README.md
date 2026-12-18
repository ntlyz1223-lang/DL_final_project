# Bimanual cube transfer with ALOHA

## Project overview

Does an overhead camera help predict the motor commands for a two-arm cube transfer? This project uses behavior cloning to learn from 50 scripted demonstrations in the [ALOHA simulator dataset](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_scripted). The right arm picks up a cube and passes it to the left arm. At each frame, a network predicts 14 expert commands from the robot state alone or from the state and an RGB image.

The **state-only MLP** achieved the lowest test error across five held-out episodes. The default demo runs that model on all 2,000 test frames using a CPU. The weights, normalization statistics and test inputs are included.

## Setup instructions

Use **Python 3.12**. Open a terminal in the directory containing this README. The commands below use a virtual environment.

1. Create the environment with `python -m venv .venv`.
2. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.
3. For a CPU installation on Linux or Windows, install the CPU wheels first. On macOS, go directly to step 4. For NVIDIA acceleration, choose matching PyTorch 2.9.1 and torchvision 0.24.1 wheels from the [PyTorch installer](https://pytorch.org/get-started/previous-versions/).

   ```bash
   python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
   ```

4. Install the project dependencies.

   ```bash
   python -m pip install -r requirements.txt
   ```

## How to run

```bash
python demo.py
```

The script loads the selected checkpoint, standardizes the observations with the training statistics and predicts each frame's motor commands. Expert actions are used for scoring only. `python src/main.py` runs the same demo. For a guided walkthrough, open [demo/demo.ipynb](demo/demo.ipynb) in a Jupyter-compatible editor, select the environment above and run all cells.

| Experiment | Command | First run |
| --- | --- | --- |
| State-only MLP | `python demo.py` | Offline |
| Small CNN | `python demo.py --model cnn` | Offline |
| ResNet-18 trained from scratch | `python demo.py --model resnet_scratch` | Downloads one checkpoint |
| ResNet-18 initialized with ImageNet | `python demo.py --model resnet_pretrained` | Downloads one checkpoint |
| Compare all four | `python demo.py --model all` | Downloads any missing ResNets |

All commands default to CPU. Add `--device auto` to use CUDA when available. The vision demos read the included test images. They do not require the full video or a simulator.

## Expected output

The default demo prints the following summary on the tested CPU environment.

```text
State-only MLP | 2,000 frames | 5 episodes
Test MSE = 0.00004146   Test MAE = 0.00409447
Saved predictions.csv, metrics.json and actions.png in results/
```

- [predictions.csv](results/predictions.csv) pairs 14 predictions with 14 expert commands for each frame.
- [metrics.json](results/metrics.json) reports mean squared error (MSE) and mean absolute error (MAE) overall, by episode and by motor. Overall metrics cover 28,000 scalar commands.
- [actions.png](results/actions.png) plots both shoulders and grippers in episode 1. The orange traces show where the predictions differ from the expert.

![Predicted and expert actions for the shoulders and grippers in test episode 1](results/actions.png)

The three vision models each write the same files in their own subdirectory under `results/`. Running `--model all` also regenerates [comparison.csv](results/comparison.csv).

## Pre-trained model downloads

| Model | Direct download | Delivery |
| --- | --- | --- |
| State-only MLP | [State-only_MLP.pth](checkpoints/State-only_MLP.pth?raw=true) | Included |
| Small CNN | [Small_CNN.pth](checkpoints/Small_CNN.pth?raw=true) | Included |
| ResNet-18 Scratch | [ResNet-18_Scratch.pth](https://drive.usercontent.google.com/download?id=1BrBjtYkSkNEaz_7j16tq23sX1_mxKFiL&export=download&confirm=t) | Google Drive, 43.4 MiB |
| ResNet-18 Pretrained | [ResNet-18_Pretrained.pth](https://drive.usercontent.google.com/download?id=1GfdnZoDNN9lBMKjxLNoczAFr3X4m1s43&export=download&confirm=t) | Google Drive, 43.4 MiB |

The demo verifies each downloaded ResNet with SHA-256 and reuses the local file. For manual installation, place the files under `checkpoints/` with their original names. See the [checksums and local ZIP instructions](checkpoints/README.md) for details.

## Results

These scores come from running the four trained checkpoints on the same 2,000 test frames with Python 3.12 and PyTorch 2.9.1 on CPU.

| Model | Parameters | Test MSE | Test MAE |
| --- | ---: | ---: | ---: |
| [State-only MLP](results/metrics.json) | 38,542 | **0.00004146** | **0.00409447** |
| [Small CNN](results/cnn/metrics.json) | 264,622 | 0.00005707 | 0.00517586 |
| [ResNet-18 Scratch](results/resnet_scratch/metrics.json) | 11,346,126 | 0.00006995 | 0.00546357 |
| [ResNet-18 Pretrained](results/resnet_pretrained/metrics.json) | 11,346,126 | 0.00009824 | 0.00726201 |

In this scripted task, adding a camera increased prediction error for all three vision architectures. The results measure imitation on recorded trajectories. Transfer success under the model's own control would require closed-loop rollouts.

The [original A100 experiment](results/reference/README.md) includes its own [comparison table](results/reference/comparison.csv), [loss curves](results/reference/loss.png) and [action traces](results/reference/actions.png). The MLP matches the original six-decimal scores. The CNN's MAE was 0.005168 in the GPU experiment and 0.005176 in this CPU evaluation. The ranking is unchanged.

## Training and reproducibility

The [data notes](data/README.md) identify the dataset revision and describe preprocessing. The [configuration](src/config.py) holds the experiment defaults.

| Setting | Value and purpose |
| --- | --- |
| Split | NumPy `default_rng(42)` shuffles whole episodes, keeping neighboring frames together. Training uses 40 episodes, validation 5 and testing 5. The test IDs are 1, 8, 13, 33 and 36. |
| State and target | Standardize each state coordinate using the 16,000 training frames. Replace standard deviations below 0.000001 with 1. Keep targets in the original action units. |
| Camera | Resize RGB frames to 224 × 168, scale to [0, 1] and apply ImageNet channel means and standard deviations. |
| Networks | The MLP uses 14 → 256 → 128 → 14 with ReLU hidden layers. Vision models concatenate 512 image features with 14 state values before the same hidden layers. Both ResNets train all layers. |
| Optimization | Adam with learning rate 0.001, batches of 64, MSE loss, 20 epochs and seed 42. Shuffle only the training loader. |
| Selection | Save the epoch with the lowest validation MSE, then load it for test scoring. |

Run each command independently from the repository root.

```bash
# Reconstruct the demo states and normalization statistics from the included tables.
python src/main.py prepare

# Reproduce the state-only training run offline.
python src/main.py train --model mlp --device cpu

# Train and compare all four architectures. A GPU is recommended.
python src/main.py train --model all --device auto

# Run the offline checks.
python -m unittest discover -s tests -v
```

Training saves new weights in `checkpoints/trained/` and histories, scores and plots in `results/trained/`. Test a new model with `python demo.py --model mlp --weights-dir checkpoints/trained`. Repeated training can produce slightly different weights across hardware and library versions.

Vision training retrieves a 66 MiB video, verifies its checksum and builds a disk-backed cache. Allow about 2.2 GiB of free space for the data. The ImageNet-initialized model also retrieves torchvision's ResNet-18 initialization when training for the first time.

## Repository layout

```text
README.md
requirements.txt
demo.py                  Quick command-line demo
src/
  main.py                Entry point for demos, data preparation and training
  model.py               MLP, CNN and ResNet-18 definitions
  utils.py               Error metrics, CSV output and plots
  config.py              Experiment settings and dataset revision
  dataset.py             Frame checks, episode splits and normalization
  vision.py              Camera alignment and preprocessing
  checkpoints.py         Weight downloads and integrity checks
  training.py            Optimization, validation and testing
data/                    Public data tables, metadata and license
checkpoints/             Trained weights and normalization statistics
demo/                    Notebook, states, expert commands and camera samples
results/                 Predictions, figures and original experiment records
tests/                   Offline regression tests
```

## Acknowledgments

- [Hugging Face LeRobot](https://huggingface.co/lerobot) publishes the [scripted ALOHA cube-transfer dataset](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_scripted) under the [Apache License 2.0](data/LICENSE-2.0.txt).
- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705), introduced the ALOHA system and simulated manipulation tasks.
- [PyTorch](https://pytorch.org/) and [torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) provide the training framework, ResNet-18 implementation and ImageNet weights. [PyAV](https://pyav.org/), [Pillow](https://python-pillow.org/), [Apache Arrow](https://arrow.apache.org/), [NumPy](https://numpy.org/) and [Matplotlib](https://matplotlib.org/) support data preparation and visualization.
