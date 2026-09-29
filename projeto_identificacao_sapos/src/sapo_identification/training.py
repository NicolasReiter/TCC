from __future__ import annotations

from pathlib import Path
from typing import Any


def train(config: dict[str, Any]) -> Path:
    """Treina um classificador inicial baseado em ResNet e salva o melhor modelo."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, random_split
        from torchvision import datasets, models, transforms
    except ImportError as exc:
        raise RuntimeError(
            "Treinamento requer as dependências opcionais: pip install -e '.[ml]'"
        ) from exc

    image_size = int(config["image"]["size"])
    data_dir = Path(config["paths"]["data_dir"])
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    validation_split = float(config["image"]["validation_split"])
    validation_size = max(1, int(len(dataset) * validation_split))
    train_size = len(dataset) - validation_size
    if train_size < 1:
        raise ValueError("O dataset precisa de imagens suficientes para treino e validação.")
    train_set, validation_set = random_split(dataset, [train_size, validation_size])
    loader_args = {
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": int(config["training"]["num_workers"]),
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_args)

    model = models.resnet18(weights="DEFAULT" if config["training"]["pretrained"] else None)
    model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0

    for _epoch in range(int(config["training"]["epochs"])):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in validation_loader:
                predictions = model(images.to(device)).argmax(dim=1)
                correct += int((predictions == labels.to(device)).sum())
                total += len(labels)
        accuracy = correct / total if total else 0.0
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            checkpoint = output_dir / "best.pt"
            torch.save({"model": model.cpu(), "classes": dataset.classes, "accuracy": accuracy}, checkpoint)
            model.to(device)
    return output_dir / "best.pt"
