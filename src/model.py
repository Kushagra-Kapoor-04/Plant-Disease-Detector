import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes=38, freeze_layers=True, pretrained=True):
    """
    Load ResNet18 pretrained on ImageNet.
    Freeze the backbone if requested and replace the classifier head.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_layers:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} total")

    return model


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU (GPU not available)")
    return device
