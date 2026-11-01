"""Train the compact FSRCNN x2 model on HR images."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from dataset import SuperResolutionDataset, find_images
from model import FSRCNN

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "frames" / "train"
DEFAULT_VAL_DATA_DIR = PROJECT_DIR / "data" / "frames" / "val"
DEFAULT_CHECKPOINT = SCRIPT_DIR / "fsrcnn_x2_best.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-data-dir", type=Path, default=DEFAULT_VAL_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument(
        "--patches-per-image",
        type=int,
        default=8,
        help="Random crops drawn from each training frame per epoch.",
    )
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Training device. 'auto' prefers CUDA, then Apple MPS, then CPU.",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_paths(
    paths: list[Path], val_fraction: float, seed: int
) -> tuple[list[Path], list[Path]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("--val-split must be between 0 and 1.")
    if len(paths) < 2:
        raise ValueError("At least two images are needed for train/validation splits.")
    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_fraction)))
    return shuffled[val_count:], shuffled[:val_count]


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: Adam | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for lr_images, hr_images in loader:
            lr_images = lr_images.to(device, non_blocking=True)
            hr_images = hr_images.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(lr_images)
            loss = criterion(predictions, hr_images)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = lr_images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patches_per_image < 1:
        raise ValueError(
            "--epochs, --batch-size, and --patches-per-image must be positive."
        )
    seed_everything(args.seed)
    device = select_device(args.device)

    image_paths = find_images(args.data_dir)
    if not image_paths:
        raise FileNotFoundError(
            f"No training frames found in {args.data_dir.resolve()}. "
            "Run prepare_video_dataset.py first."
        )
    explicit_val_paths = find_images(args.val_data_dir)
    if explicit_val_paths:
        train_paths = image_paths
        val_paths = explicit_val_paths
        val_root = args.val_data_dir
    else:
        print(
            f"No explicit validation frames found in {args.val_data_dir}; "
            "using a deterministic random split."
        )
        train_paths, val_paths = split_paths(
            image_paths, args.val_split, args.seed
        )
        val_root = args.data_dir

    train_dataset = SuperResolutionDataset(
        args.data_dir,
        patch_size=args.patch_size,
        train=True,
        patches_per_image=args.patches_per_image,
        image_paths=train_paths,
    )
    val_dataset = SuperResolutionDataset(
        val_root,
        patch_size=args.patch_size,
        train=False,
        image_paths=val_paths,
    )
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = FSRCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    best_val_loss = math.inf
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Training on {device} with {len(train_dataset)} train and "
        f"{len(val_dataset)} validation images."
    )
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        val_psnr = 10.0 * math.log10(1.0 / max(val_loss, 1e-12))

        saved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "val_loss": val_loss,
                },
                args.checkpoint,
            )
            saved = f" | saved {args.checkpoint.name}"

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train MSE {train_loss:.6f} | val MSE {val_loss:.6f} | "
            f"val PSNR {val_psnr:.2f} dB | lr {current_lr:.2e}{saved}"
        )


if __name__ == "__main__":
    main()
