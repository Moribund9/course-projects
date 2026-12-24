"""Prepare features on fixed, disjoint Middlebury 2006 scene splits."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

from .boundary import BASE_CHANNELS, boundary_features
from .stereo import read_image, read_pair, stereo_features


TRAIN_SCENES = (
    "Aloe", "Baby1", "Bowling1", "Cloth1", "Flowerpots", "Lampshade1", "Midd1", "Monopoly",
)
VALIDATION_SCENES = ("Plastic", "Rocks1", "Wood1")
HOLDOUT_2005 = ("Books", "Laundry", "Moebius")
HOLDOUT_2006 = ("Baby2", "Bowling2", "Cloth2")
HOLDOUT_SCENES = HOLDOUT_2005 + HOLDOUT_2006
CACHE_INPUTS = ("view1.png", "view5.png", "disp1.png")
CACHE_VERSION = "fullsize-v1"
BOUNDARY_CACHE_VERSION = "boundary-v1"
DATA_URL = "https://vision.middlebury.edu/stereo/data/scenes2006/FullSize/zip-2views/"
HOLDOUT_URL = "https://vision.middlebury.edu/stereo/data/scenes2005/FullSize/zip-2views/"


def cache_path(cache: Path, scene: str, boundary: bool = False) -> Path:
    version = BOUNDARY_CACHE_VERSION if boundary else CACHE_VERSION
    return cache / f"{scene}-{version}.npy"


def save_cache(path: Path, features: np.ndarray, target: np.ndarray) -> None:
    stream = NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.save(stream, np.concatenate((features, target[None].astype(np.float32))))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def unpack_scene(archives: Path, data: Path, name: str, source: str) -> Path:
    archive_path = archives / f"{name}-2views.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing {archive_path}. Download it from {source}")
    scene = data / name
    scene.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        for file in CACHE_INPUTS:
            (scene / file).write_bytes(archive.read(f"{name}/{file}"))
    return scene


def prepare_holdout(archives: Path, data: Path) -> None:
    for name in HOLDOUT_SCENES:
        scene = data / name
        if not all((scene / file).is_file() for file in CACHE_INPUTS):
            unpack_scene(archives, data, name, HOLDOUT_URL if name in HOLDOUT_2005 else DATA_URL)
        left, _ = read_pair(scene)
        if read_image(scene / "disp1.png").shape != left.shape[:2]:
            raise ValueError(f"Invalid disparity shape: {scene}")
    print(f"{len(HOLDOUT_SCENES)} holdout scenes are ready in {data}.")


def prepare(archives: Path, data: Path, cache: Path) -> None:
    scenes = TRAIN_SCENES + VALIDATION_SCENES
    pending = [name for name in scenes if not cache_path(cache, name).is_file()]
    for name in pending:
        archive_path = archives / f"{name}-2views.zip"
        if not archive_path.is_file():
            raise FileNotFoundError(f"Missing {archive_path}. Download it from {DATA_URL}")
    cache.mkdir(parents=True, exist_ok=True)
    for name in pending:
        scene = unpack_scene(archives, data, name, DATA_URL)
        left, right = read_pair(scene)
        target = read_image(scene / "disp1.png")
        if target.shape != left.shape[:2]:
            raise ValueError(f"Invalid disparity shape: {scene}")
        features = stereo_features(left, right)
        path = cache_path(cache, name)
        save_cache(path, features, target)
        print(f"Prepared {name}: {target.shape[1]} x {target.shape[0]}", flush=True)
    print(f"Training features for {len(scenes)} scenes are ready in {cache}.")


def prepare_boundary(cache: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for scene in TRAIN_SCENES + VALIDATION_SCENES:
        output = cache_path(destination, scene, boundary=True)
        if output.is_file():
            continue
        source = cache_path(cache, scene)
        original = np.load(source, mmap_mode="r", allow_pickle=False)
        if original.ndim != 3 or original.shape[0] != BASE_CHANNELS + 1:
            raise ValueError(f"Unexpected base cache layout: {source}")
        save_cache(output, boundary_features(original[:-1]), original[-1])
        print(f"Prepared boundary prior for {scene}", flush=True)
    print(f"Boundary features are ready in {destination}.")
