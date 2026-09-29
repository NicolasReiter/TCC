from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, set_seed
from .inference import predict_image
from .training import train


def train_command() -> None:
    parser = argparse.ArgumentParser(description="Treina o identificador de sapos.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    print(f"Checkpoint salvo em: {train(config)}")


def predict_command() -> None:
    parser = argparse.ArgumentParser(description="Identifica um sapo em uma imagem.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()
    result = predict_image(args.model, args.image, args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))
