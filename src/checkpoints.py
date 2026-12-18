"""Retrieve the two optional vision checkpoints and validate their exact contents."""

import hashlib
import shutil
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

from .config import CHECKPOINTS, weight_name

# The two smaller networks ship with the repository. Each ResNet is about 43 MiB.
REMOTE = {
    "resnet_scratch": (
        "1BrBjtYkSkNEaz_7j16tq23sX1_mxKFiL",
        "5dabbfe49318767d8fe2bf63bcb6f2f846d49b53c261398c2c2fbf61f8f245f0",
    ),
    "resnet_pretrained": (
        "1GfdnZoDNN9lBMKjxLNoczAFr3X4m1s43",
        "4a09c586c0c19384c1a340461bc0bcee776b238d5b9b60d7268a936ce20f32ea",
    ),
}


def get_checkpoint(key, directory=CHECKPOINTS):
    """Keep user-specified weights local. Download only missing default ResNets."""
    path = directory / weight_name(key)
    if key not in REMOTE or directory != CHECKPOINTS:
        return path
    file_id, digest = REMOTE[key]
    if path.exists():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(
                    f"Unexpected weights at {path}. Use --weights-dir for custom models."
                )
        return path

    url = (
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    )
    print(f"Downloading {path.name} from Google Drive...", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    # Download to a temporary file so an interrupted transfer cannot become a checkpoint.
    with NamedTemporaryFile(dir=directory, delete=False) as file:
        temp = Path(file.name)
    try:
        with urlopen(url, timeout=120) as response, temp.open("wb") as file:
            shutil.copyfileobj(response, file)
        with temp.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() != digest:
                raise ValueError("The downloaded file failed its SHA-256 check.")
        temp.replace(path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not fetch {path.name}. Use the README download link and save it in checkpoints/."
        ) from exc
    finally:
        temp.unlink(missing_ok=True)
    return path


def read_archive(archive, directory, keys):
    """Copy only requested checkpoints, ignoring any other files in the export."""
    with ZipFile(archive) as zf:
        for key in keys:
            name = weight_name(key)
            candidates = [
                member
                for member in zf.infolist()
                if PurePosixPath(member.filename).name == name and not member.is_dir()
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected one file named {name} in {archive}.")
            item = candidates[0]
            if item.file_size > 64 * 1024**2:
                raise ValueError(f"Unexpected size for {name}.")
            # Write a known filename, never an archive-controlled path.
            with zf.open(item) as file, (directory / name).open("xb") as target:
                shutil.copyfileobj(file, target)
