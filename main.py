import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import get_dataloaders
from src.evaluate import evaluate, plot_history, plot_sample_predictions
from src.model import build_model, get_device
from src.train import train_model


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("Step 1/4 — Loading dataset...")
    train_loader, val_loader, classes = get_dataloaders(batch_size=32)

    with open("models/classes.json", "w", encoding="utf-8") as file_handle:
        json.dump(classes, file_handle)

    print("\nStep 2/4 — Building model (ResNet18 + transfer learning)...")
    device = get_device()
    model = build_model(num_classes=len(classes), freeze_layers=True)

    print("\nStep 3/4 — Training (10 epochs)...")
    history = train_model(model, train_loader, val_loader, device, num_epochs=10, lr=0.001)
    plot_history(history)

    print("\nStep 4/4 — Evaluating...")
    model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
    evaluate(model, val_loader, classes, device)
    plot_sample_predictions(model, val_loader, classes, device)

    print("\nDone. Run: python -m uvicorn app:app --reload")


if __name__ == "__main__":
    main()
