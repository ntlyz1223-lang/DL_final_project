"""Optional top-camera input for the CNN and ResNet experiments."""

import hashlib
import shutil
from urllib.request import urlopen

import numpy as np
from PIL import Image

from .config import DATA, FPS, FRAMES_PER_EPISODE, IMAGE_SIZE, VIDEO_SHA256, VIDEO_URL


def check_alignment(count):
    """Check episode start times against row offsets before joining video to states."""
    import pyarrow.parquet as pq

    meta = pq.read_table(DATA / "episodes.parquet")
    start = meta["dataset_from_index"].to_numpy()
    camera = meta["videos/observation.images.top/from_timestamp"].to_numpy()
    if not (
        np.array_equal(start, np.arange(0, count, FRAMES_PER_EPISODE))
        and np.array_equal(start, np.rint(camera * FPS))
    ):
        raise ValueError("Video start times and table offsets disagree.")


def video_file(cache):
    path = cache / "top.mp4"
    source = path if path.exists() else path.with_suffix(".part")
    if not path.exists():
        print("Downloading the ALOHA top-camera video (66 MiB)...", flush=True)
        with urlopen(VIDEO_URL, timeout=120) as response, source.open("wb") as target:
            shutil.copyfileobj(response, target)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != VIDEO_SHA256:
            raise ValueError(
                f"Video checksum mismatch. Check {source} against the dataset revision."
            )
    if source != path:
        source.replace(path)
    return path


def load_images(count, cache=None):
    """Build a disk-backed uint8 array once so training can shuffle by global index."""
    import av

    check_alignment(count)
    cache = DATA / "cache" if cache is None else cache
    cache.mkdir(parents=True, exist_ok=True)
    width, height = IMAGE_SIZE
    shape = (count, height, width, 3)
    path = cache / f"rgb-{VIDEO_SHA256[:8]}-{width}x{height}.npy"
    if not path.exists():
        video = video_file(cache)
        tmp = path.with_suffix(".partial")
        images = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
        n = 0
        with av.open(str(video)) as container:
            if float(container.streams.video[0].average_rate) != FPS:
                raise ValueError("Unexpected video frame rate.")
            for frame in container.decode(video=0):
                if n == count:
                    raise ValueError("More video frames than observations.")
                images[n] = frame.to_image().resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
                n += 1
                if n % 5000 == 0:
                    print(f"Decoded {n:,} of {count:,} frames.", flush=True)
        if n != count:
            raise ValueError(f"Decoded {n} frames for {count} observations.")
        images.flush()
        del images
        tmp.replace(path)
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    if images.shape != shape or images.dtype != np.uint8:
        raise ValueError(f"Unexpected image cache at {path}.")
    return images


def prepare_test_images(indices, count, cache=None):
    """Store the held-out RGB frames losslessly as differences between successive frames."""
    from .config import SAMPLES

    images = load_images(count, cache)[indices]
    # Unsigned byte differences wrap modulo 256. Cumulative addition exactly reverses this.
    images[1:] = images[1:] - images[:-1]
    np.savez_compressed(SAMPLES.with_name("test_rgb.npz"), indices=indices, delta=images)
    print(f"Saved {len(indices):,} held-out camera frames.")


def load_test_images(frames):
    from .config import SAMPLES

    path = SAMPLES.with_name("test_rgb.npz")
    indices = frames["episode"] * FRAMES_PER_EPISODE + frames["frame"]
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["indices"], indices):
            raise ValueError("Test image indices disagree with the demo states.")
        pixels = archive["delta"]
    width, height = IMAGE_SIZE
    if pixels.shape != (len(indices), height, width, 3) or pixels.dtype != np.uint8:
        raise ValueError("Unexpected image array in test_rgb.npz.")
    for i in range(1, len(pixels)):
        pixels[i] += pixels[i - 1]
    return pixels
