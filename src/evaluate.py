import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

OUTPUTS_DIR = "outputs"


def evaluate(model, val_loader, classes, device):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()

    print(f"\nValidation accuracy: {acc * 100:.2f}%")
    print(classification_report(all_labels, all_preds, target_names=classes))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, xticklabels=classes, yticklabels=classes, cmap="Blues", linewidths=0.3)
    plt.title("Confusion matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved outputs/confusion_matrix.png")
    return acc


def plot_history(history):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], "--", label="Val")
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Cross-entropy loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [accuracy * 100 for accuracy in history["train_acc"]], label="Train")
    ax2.plot(epochs, [accuracy * 100 for accuracy in history["val_acc"]], "--", label="Val")
    ax2.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved outputs/training_curves.png")


def plot_sample_predictions(model, val_loader, classes, device, num_samples=6):
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    model.eval()

    images, labels = next(iter(val_loader))
    images = images.to(device)

    with torch.no_grad():
        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()

    images = images.cpu().permute(0, 2, 3, 1).numpy()
    images = np.clip((images * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)

    num_samples = min(num_samples, len(images))
    plt.figure(figsize=(14, 8))
    for index in range(num_samples):
        plt.subplot(2, (num_samples + 1) // 2, index + 1)
        plt.imshow(images[index])
        plt.axis("off")
        true_index = int(labels[index].item())
        predicted_index = int(predictions[index])
        plt.title(f"T: {classes[true_index]}\nP: {classes[predicted_index]}", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "sample_predictions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved outputs/sample_predictions.png")
