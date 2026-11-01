"""Image and video-frame data utilities for 2x super-resolution."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def find_images(root: str | Path) -> list[Path]:
    """Return supported image files below *root* in deterministic order."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(
        path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
    )


class SuperResolutionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Create paired LR/HR RGB patches from high-resolution source images.

    The returned tensors contain float32 values in ``[0, 1]``. For a
    ``patch_size`` of 96 and ``scale`` of 2, each item is:
    ``lr=[3, 48, 48]`` and ``hr=[3, 96, 96]``.
    """

    def __init__(
        self,
        root: str | Path,
        patch_size: int = 96,
        train: bool = True,
        scale: int = 2,
        patches_per_image: int = 1,
        image_paths: Sequence[str | Path] | None = None,
    ) -> None:
        if scale < 2:
            raise ValueError("scale must be at least 2")
        if patch_size <= 0 or patch_size % scale:
            raise ValueError("patch_size must be positive and divisible by scale")
        if patches_per_image < 1:
            raise ValueError("patches_per_image must be positive")

        self.root = Path(root)
        self.patch_size = patch_size
        self.train = train
        self.scale = scale
        self.patches_per_image = patches_per_image
        self.image_paths = (
            [Path(path) for path in image_paths]
            if image_paths is not None
            else find_images(self.root)
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No supported images found in {self.root.resolve()}")

    def __len__(self) -> int:
        return len(self.image_paths) * self.patches_per_image

    def _crop(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if width < self.patch_size or height < self.patch_size:
            enlargement = max(self.patch_size / width, self.patch_size / height)
            image = image.resize(
                (round(width * enlargement), round(height * enlargement)),
                Image.Resampling.BICUBIC,
            )
            width, height = image.size

        if self.train:
            left = random.randint(0, width - self.patch_size)
            top = random.randint(0, height - self.patch_size)
        else:
            left = (width - self.patch_size) // 2
            top = (height - self.patch_size) // 2
        return image.crop(
            (left, top, left + self.patch_size, top + self.patch_size)
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_index = index % len(self.image_paths)
        with Image.open(self.image_paths[image_index]) as source:
            hr = self._crop(source.convert("RGB"))

        if self.train:
            if random.random() < 0.5:
                hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                hr = hr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            rotation = random.randint(0, 3)
            if rotation:
                hr = hr.rotate(90 * rotation)

        lr_size = (hr.width // self.scale, hr.height // self.scale)
        lr = hr.resize(lr_size, Image.Resampling.BICUBIC)
        return to_tensor(lr), to_tensor(hr)


def generate_sample_dataset(
    output_dir: str | Path,
    count: int = 20,
    size: tuple[int, int] = (384, 216),
    seed: int = 42,
) -> list[Path]:
    """Generate small synthetic HR images for an offline end-to-end smoke run."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    width, height = size

    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    paths: list[Path] = []

    for index in range(count):
        phase = index / max(count, 1)
        red = np.broadcast_to((x + phase) % 1.0, (height, width))
        green = np.broadcast_to((y + phase * 0.5) % 1.0, (height, width))
        blue = 0.5 + 0.25 * np.sin(12.0 * x + index) * np.cos(10.0 * y)
        image_array = np.stack((red, green, blue), axis=-1)
        noise = rng.normal(0.0, 0.015, image_array.shape)
        image_array = np.clip((image_array + noise) * 255.0, 0, 255).astype(
            np.uint8
        )
        image = Image.fromarray(image_array, mode="RGB")

        draw = ImageDraw.Draw(image)
        color = tuple(int(value) for value in rng.integers(32, 256, size=3))
        x0 = int(rng.integers(0, width // 2))
        y0 = int(rng.integers(0, height // 2))
        x1 = int(rng.integers(width // 2, width))
        y1 = int(rng.integers(height // 2, height))
        draw.ellipse((x0, y0, x1, y1), outline=color, width=3)

        path = output_dir / f"sample_{index:03d}.png"
        image.save(path)
        paths.append(path)

    return paths


def extract_video_frames(
    video_path: str | Path,
    output_dir: str | Path,
    every_nth_frame: int = 1,
) -> list[Path]:
    """Extract frames when optional OpenCV is installed (``pip install opencv-python``)."""
    if every_nth_frame < 1:
        raise ValueError("every_nth_frame must be at least 1")
    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "Video extraction requires optional dependency opencv-python."
        ) from error

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    written: list[Path] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % every_nth_frame == 0:
                path = output_dir / f"frame_{frame_index:08d}.png"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"Could not write frame to {path}")
                written.append(path)
            frame_index += 1
    finally:
        capture.release()
    return written


if __name__ == "__main__":
    sample_dir = Path(__file__).resolve().parent / "sample_data"
    if not find_images(sample_dir):
        generate_sample_dataset(sample_dir)
    dataset = SuperResolutionDataset(sample_dir)
    low_resolution, high_resolution = dataset[0]
    print(f"LR {tuple(low_resolution.shape)} -> HR {tuple(high_resolution.shape)}")
