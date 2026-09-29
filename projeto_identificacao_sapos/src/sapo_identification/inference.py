from __future__ import annotations

from pathlib import Path
from typing import Any


def predict_image(
    model_path: str | Path,
    image_path: str | Path,
    confidence_threshold: float = 0.70,
) -> dict[str, Any]:
    """Classifica uma imagem e retorna indivíduo, confiança e classe rejeitada."""
    try:
        import torch
        from PIL import Image
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError(
            "Inferência requer as dependências opcionais: pip install -e '.[ml]'"
        ) from exc

    checkpoint = torch.load(model_path, map_location="cpu")
    classes = checkpoint["classes"]
    model = checkpoint["model"]
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        probabilities = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0]
    confidence, index = torch.max(probabilities, dim=0)
    score = float(confidence)
    label = classes[int(index)] if score >= confidence_threshold else "desconhecido"
    return {"individual": label, "confidence": score}
