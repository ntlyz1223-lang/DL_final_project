# Trained weights

Each file is the original PyTorch `state_dict` selected by validation MSE. The [normalization parameters](state_stats.json) were reconstructed from the 40 training episodes. `src/model.py` loads weights with `weights_only=True` and checks all parameter names and tensor shapes.

| File | SHA-256 |
| --- | --- |
| [State-only_MLP.pth](State-only_MLP.pth?raw=true) | `8dd3a4ec286a928410e1cdf51bc078c6968925c146f95f088f1684580c4fd425` |
| [Small_CNN.pth](Small_CNN.pth?raw=true) | `1d6905161159ac8ce0dd663b35d6972c8d030b12104b808a1f095ee2ba3c0f95` |
| [ResNet-18_Scratch.pth](https://drive.usercontent.google.com/download?id=1BrBjtYkSkNEaz_7j16tq23sX1_mxKFiL&export=download&confirm=t) | `5dabbfe49318767d8fe2bf63bcb6f2f846d49b53c261398c2c2fbf61f8f245f0` |
| [ResNet-18_Pretrained.pth](https://drive.usercontent.google.com/download?id=1GfdnZoDNN9lBMKjxLNoczAFr3X4m1s43&export=download&confirm=t) | `4a09c586c0c19384c1a340461bc0bcee776b238d5b9b60d7268a936ce20f32ea` |

The default MLP and small CNN ship with the repository. The demo downloads missing ResNet weights here on first use and verifies the checksums. For a manual download, save the files in this directory with the names shown above. The Google Drive file pages are available for [ResNet-18 Scratch](https://drive.google.com/file/d/1BrBjtYkSkNEaz_7j16tq23sX1_mxKFiL/view?usp=sharing) and [ResNet-18 Pretrained](https://drive.google.com/file/d/1GfdnZoDNN9lBMKjxLNoczAFr3X4m1s43/view?usp=sharing).

New training runs write to `trained/`. To test a local folder, run `python demo.py --model all --weights-dir checkpoints/trained` from the repository root after training all four models. To test a ZIP export, use `python demo.py --model all --weights-zip models.zip`. The loader accepts nested folders and reads only the requested filenames. The local options write to `results/evaluation/` and make no network requests. Use only checkpoints from trusted sources.
