import torch
from PIL import Image

from src.dataset import get_transforms


def predict_image(model, image_path, classes, device):
    """Single-image inference for CLI and FastAPI."""
    transform = get_transforms("val")
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        top5_probs, top5_idx = torch.topk(probabilities, k=5)

    return [
        {
            "class": classes[index.item()],
            "probability": round(probability.item(), 4),
        }
        for probability, index in zip(top5_probs, top5_idx)
    ]
