"""Train the clothing classifier.

    python train.py                  # uses the GPU if there is one
    python train.py --epochs 20      # train for longer
    python train.py --device cpu     # force the CPU, to compare speed
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from data import load
from model import FashionCNN

VALIDATION_SIZE = 5000


def parse_args():
    parser = argparse.ArgumentParser(description="Train the clothing classifier.")
    parser.add_argument("--epochs", type=int, default=10, help="passes over the training data")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--limit", type=int, help="use only this many training images")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="where to save results")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def train_one_epoch(model, images, labels, optimizer, batch_size):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = torch.zeros((), device=images.device)
    for batch in torch.randperm(len(images), device=images.device).split(batch_size):
        loss = loss_fn(model(images[batch]), labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(batch)
    return total_loss.item() / len(images)


@torch.no_grad()
def accuracy(model, images, labels, batch_size=1000):
    model.eval()
    correct = sum(
        (model(x).argmax(dim=1) == y).sum().item()
        for x, y in zip(images.split(batch_size), labels.split(batch_size))
    )
    return correct / len(images)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "model.pt"

    name = torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU"
    print(f"Training on: {name}")

    # Hold back some training images to choose the best epoch. The test images
    # are only used once, at the very end.
    images, labels = load(train=True, device=args.device)
    val_images, val_labels = images[-VALIDATION_SIZE:], labels[-VALIDATION_SIZE:]
    images, labels = images[:-VALIDATION_SIZE][: args.limit], labels[:-VALIDATION_SIZE][: args.limit]

    model = FashionCNN().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        loss = train_one_epoch(model, images, labels, optimizer, args.batch_size)
        seconds = time.perf_counter() - start
        val_accuracy = accuracy(model, val_images, val_labels)
        history.append({"epoch": epoch, "loss": loss, "val_accuracy": val_accuracy, "seconds": seconds})
        print(f"Epoch {epoch:2d}/{args.epochs} | loss {loss:.3f} | validation {val_accuracy:.1%} | {seconds:.1f}s", flush=True)
        if val_accuracy > best:
            best = val_accuracy
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    test_accuracy = accuracy(model, *load(train=False, device=args.device))
    print(f"Test accuracy of the best model: {test_accuracy:.1%}")

    results = {"device": name, "test_accuracy": test_accuracy, "history": history}
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved the model and results to {args.out}/")


if __name__ == "__main__":
    main()
