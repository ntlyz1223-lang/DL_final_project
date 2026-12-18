# ALOHA data and provenance

The [LeRobot cube-transfer dataset](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_scripted/tree/c5467ba9059e4c65f27775ced212076980a173fb) contains 50 scripted demonstrations. The right arm picks up a red cube and transfers it to the left arm. Each episode has 400 samples, recorded at 50 Hz over eight seconds.

## Source files

The files below retain the contents of the public dataset at revision `c5467ba9059e4c65f27775ced212076980a173fb`. Short local names keep the training code independent of the download directory.

| Local file | Original path |
| --- | --- |
| [frames.parquet](frames.parquet) | `data/chunk-000/file-000.parquet` |
| [episodes.parquet](episodes.parquet) | `meta/episodes/chunk-000/file-000.parquet` |
| [info.json](info.json) | `meta/info.json` |
| `cache/top.mp4`, fetched for vision training | [videos/observation.images.top/chunk-000/file-000.mp4](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_scripted/resolve/c5467ba9059e4c65f27775ced212076980a173fb/videos/observation.images.top/chunk-000/file-000.mp4) |

## Derived files

- `demo/test_episodes.npz` contains raw float32 `state` and `action` arrays of shape `(2000, 14)`, plus `episode`, `frame` and `timestamp`. Each arm contributes six joint readings and one gripper reading. The left arm comes first. See `info.json` for the exact motor order.
- `demo/test_rgb.npz` contains the corresponding 2,000 RGB frames, resized from 640 × 480 to 224 × 168 with bilinear interpolation. The archive stores global frame indices and lossless byte differences between successive frames. `src/vision.py` reverses the differences before normalization.
- `checkpoints/state_stats.json` records the episode IDs in each split, the split seed, and the training means and standard deviations.

The original dataset exposes a single split. The project assigns complete episodes to training, validation and testing. The loader checks global indices, timestamps, frame continuity, dimensions and finite values. The video loader also verifies the source checksum, camera start times and frame count.

From the repository root, `python src/main.py prepare` regenerates the tabular test inputs and statistics. `python src/main.py prepare --images` also rebuilds the camera inputs from the video. Rebuilding the images needs roughly 2.2 GiB of cache space.

The dataset card credits Hugging Face LeRobot and lists the [Apache License 2.0](LICENSE-2.0.txt). The test arrays, camera frames and statistics are derived from that dataset.
