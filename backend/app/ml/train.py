import os
import sys
import argparse
from pathlib import Path
import torch  # type: ignore
import torch.nn as nn  # type: ignore
from torch.utils.data import DataLoader  # type: ignore

# Add project root to sys.path if running directly
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.ml.dataset import SatelliteDataset
from app.ml.model import SatQUNet


def train(
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-3,
    num_samples: int = 60,
    img_size: int = 256,
    num_classes: int = 4,
    save_path: str = "app/ml/weights/satq_model.pt"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SatQ ML] Initializing training on device: {device}")

    # Dataset & DataLoader
    dataset = SatelliteDataset(
        num_samples=num_samples,
        img_size=(img_size, img_size),
        num_classes=num_classes,
        is_train=True
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # Initialize Model, Loss, Optimizer
    model = SatQUNet(in_channels=3, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    print(f"[SatQ ML] Model initialized: SatQUNet ({sum(p.numel() for p in model.parameters())} params)")
    print(f"[SatQ ML] Beginning training for {epochs} epochs (Batch size: {batch_size}, LR: {lr})...")

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        correct_pixels = 0
        total_pixels = 0

        for batch_idx, (images, masks) in enumerate(dataloader):
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct_pixels += (preds == masks).sum().item()
            total_pixels += masks.numel()

        epoch_loss = running_loss / len(dataloader)
        epoch_acc = (correct_pixels / total_pixels) * 100.0
        print(f"  --> Epoch [{epoch}/{epochs}] Loss: {epoch_loss:.4f} | Pixel Accuracy: {epoch_acc:.2f}%")

    # Ensure weights directory exists
    save_file = Path(save_path)
    if not save_file.is_absolute():
        save_file = project_root / save_path
    save_file.parent.mkdir(parents=True, exist_ok=True)

    # Save model weights and metadata
    torch.save({
        "epoch": epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "num_classes": num_classes,
        "img_size": (img_size, img_size),
        "in_channels": 3,
        "loss": epoch_loss,
        "accuracy": epoch_acc
    }, str(save_file))

    print(f"[SatQ ML] Training complete! Weights successfully saved to: {save_file}")
    return str(save_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train / Fine-tune SatQ AI Satellite Segmentation Model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--num-samples", type=int, default=60, help="Number of training samples")
    parser.add_argument("--img-size", type=int, default=256, help="Image spatial resolution (square)")
    parser.add_argument("--num-classes", type=int, default=4, help="Number of output segmentation classes")
    parser.add_argument("--save-path", type=str, default="app/ml/weights/satq_model.pt", help="Path to save weights")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_samples=args.num_samples,
        img_size=args.img_size,
        num_classes=args.num_classes,
        save_path=args.save_path
    )
